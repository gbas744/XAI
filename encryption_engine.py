"""
Hybrid AES–ECC encryption engine.
Implements four adaptive security levels following the paper's Table I.
"""
import os
import hashlib
import time
from typing import Dict, Tuple

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.backends import default_backend

from config import ENCRYPTION_POLICIES, score_to_level


# ═══════════════════════════════════════════════════════════════════════════
# Hash helpers
# ═══════════════════════════════════════════════════════════════════════════

_HASH_MAP = {
    "sha256":   hashlib.sha256,
    "sha3_256": hashlib.sha3_256,
    "sha3_512": hashlib.sha3_512,
}


def compute_hash(data: bytes, func_name: str) -> str:
    h = _HASH_MAP[func_name](data)
    return h.hexdigest()


# ═══════════════════════════════════════════════════════════════════════════
# ECC key exchange (ECDH)
# ═══════════════════════════════════════════════════════════════════════════

def generate_ecc_keypair():
    """Generate an ECC key pair on SECP256R1."""
    private_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
    public_key = private_key.public_key()
    return private_key, public_key


def ecdh_derive_key(private_key, peer_public_key, key_length_bytes: int) -> bytes:
    """Derive a symmetric key via ECDH + HKDF."""
    shared_secret = private_key.exchange(ec.ECDH(), peer_public_key)
    derived = HKDF(
        algorithm=hashes.SHA256(),
        length=key_length_bytes,
        salt=None,
        info=b"aes-ecc-hybrid",
        backend=default_backend(),
    ).derive(shared_secret)
    return derived


# ═══════════════════════════════════════════════════════════════════════════
# AES encryption / decryption
# ═══════════════════════════════════════════════════════════════════════════

def aes_encrypt(plaintext: bytes, key: bytes) -> Tuple[bytes, bytes]:
    """AES-CBC encrypt. Returns (iv, ciphertext)."""
    iv = os.urandom(16)
    padder = sym_padding.PKCS7(128).padder()
    padded = padder.update(plaintext) + padder.finalize()

    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    enc = cipher.encryptor()
    ct = enc.update(padded) + enc.finalize()
    return iv, ct


def aes_decrypt(iv: bytes, ciphertext: bytes, key: bytes) -> bytes:
    """AES-CBC decrypt."""
    cipher = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    dec = cipher.decryptor()
    padded = dec.update(ciphertext) + dec.finalize()

    unpadder = sym_padding.PKCS7(128).unpadder()
    return unpadder.update(padded) + unpadder.finalize()


# ═══════════════════════════════════════════════════════════════════════════
# Unified encrypt / decrypt per policy
# ═══════════════════════════════════════════════════════════════════════════

def encrypt_email(plaintext: bytes, level: str) -> Dict:
    """
    Encrypt using the policy for `level`.
    Returns a dict with all artefacts needed for decryption + audit.
    """
    policy = ENCRYPTION_POLICIES[level]
    key_bytes = policy["aes_bits"] // 8

    result: Dict = {"level": level, "policy": policy}

    if policy["use_ecc"]:
        # Sender and receiver key-pairs
        sender_priv, sender_pub = generate_ecc_keypair()
        recvr_priv, recvr_pub  = generate_ecc_keypair()
        aes_key = ecdh_derive_key(sender_priv, recvr_pub, key_bytes)
        result["sender_pub"] = sender_pub
        result["recvr_priv"] = recvr_priv
        result["recvr_pub"] = recvr_pub
    else:
        aes_key = os.urandom(key_bytes)

    result["aes_key"] = aes_key

    iv, ct = aes_encrypt(plaintext, aes_key)
    result["iv"] = iv
    result["ciphertext"] = ct

    digest = compute_hash(plaintext, policy["hash_func"])
    result["hash"] = digest

    return result


def decrypt_email(packet: Dict) -> bytes:
    """Decrypt from the packet returned by encrypt_email (or static baselines)."""
    return aes_decrypt(packet["iv"], packet["ciphertext"], packet["aes_key"])


def compute_packet_overhead_bytes(packet: Dict, plaintext_len: int) -> dict:
    """
    Compute exact wire-format byte overhead:
      - Ciphertext padding overhead (PKCS7: 1..16 bytes)
      - 16-byte IV
      - ECC ephemeral public key (65 bytes uncompressed SEC1 or 0 if no ECC)
      - Integrity digest (32 bytes for SHA-256 / SHA3-256; 64 bytes for SHA3-512)
    """
    ct_pad = len(packet["ciphertext"]) - plaintext_len
    iv_bytes = len(packet["iv"])
    ecc_pub_bytes = 65 if packet.get("policy", {}).get("use_ecc") else 0
    digest_bytes = len(packet["hash"]) // 2   # hex string -> raw bytes
    total_overhead = ct_pad + iv_bytes + ecc_pub_bytes + digest_bytes
    return {
        "padding_bytes": ct_pad,
        "iv_bytes": iv_bytes,
        "ecc_pub_bytes": ecc_pub_bytes,
        "digest_bytes": digest_bytes,
        "total_overhead_bytes": total_overhead,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Static baselines for benchmarking
# ═══════════════════════════════════════════════════════════════════════════

def static_aes128_encrypt(plaintext: bytes) -> Dict:
    """Baseline 0: Static AES-128-CBC + SHA-256, no ECC."""
    key = os.urandom(16)
    iv, ct = aes_encrypt(plaintext, key)
    digest = hashlib.sha256(plaintext).hexdigest()
    return {"iv": iv, "ciphertext": ct, "aes_key": key, "hash": digest}


def static_aes256_encrypt(plaintext: bytes) -> Dict:
    """Baseline 1: Static AES-256-CBC, no ECC."""
    key = os.urandom(32)
    iv, ct = aes_encrypt(plaintext, key)
    digest = hashlib.sha256(plaintext).hexdigest()
    return {"iv": iv, "ciphertext": ct, "aes_key": key, "hash": digest}


def static_hybrid_aes256_ecc_encrypt(plaintext: bytes) -> Dict:
    """Baseline 2: Static AES-256-CBC + ECC + SHA3-512 (always full strength)."""
    sender_priv, sender_pub = generate_ecc_keypair()
    recvr_priv, recvr_pub  = generate_ecc_keypair()
    aes_key = ecdh_derive_key(sender_priv, recvr_pub, 32)
    iv, ct = aes_encrypt(plaintext, aes_key)
    digest = hashlib.sha3_512(plaintext).hexdigest()
    return {"iv": iv, "ciphertext": ct, "aes_key": aes_key, "hash": digest}
