"""
Data loader: reads the Enron Email CSV, parses RFC-822 messages,
and returns a list of structured email dicts.
"""
import csv
import email
import sys
import os
from email import policy as email_policy
from typing import List, Dict, Optional

from config import DATA_DIR, MAX_EMAILS

# Increase CSV field-size limit for large raw messages
csv.field_size_limit(10 * 1024 * 1024)   # 10 MB


def _extract_plain_text(msg: email.message.Message) -> str:
    """Extract concatenated plain-text parts from a parsed email."""
    parts = []
    if msg.is_multipart():
        for part in msg.walk():
            ct = part.get_content_type()
            if ct == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    parts.append(payload.decode("utf-8", errors="replace"))
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            parts.append(payload.decode("utf-8", errors="replace"))
    return "\n".join(parts)


def _safe_header(msg: email.message.Message, name: str) -> str:
    """Safely convert an email header (str or Header object) to str."""
    val = msg.get(name, "")
    if val is None:
        return ""
    return str(val).strip()


def _count_recipients(msg: email.message.Message) -> int:
    """Count unique recipients across To, Cc, Bcc."""
    count = 0
    for header in ("to", "cc", "bcc"):
        val = _safe_header(msg, header)
        if val:
            count += len([a.strip() for a in val.split(",") if a.strip()])
    return count


def _count_attachments(msg: email.message.Message) -> int:
    """Count non-inline, non-text attachments."""
    if not msg.is_multipart():
        return 0
    return sum(
        1 for part in msg.walk()
        if part.get_content_disposition() == "attachment"
    )


def load_enron_csv(csv_path: Optional[str] = None,
                   max_rows: int = MAX_EMAILS) -> List[Dict]:
    """
    Load the Enron email CSV (columns: file, message) and return a list of
    structured dicts with keys:
      sender, recipients, subject, body, date, recipient_count,
      attachment_count, raw_headers
    """
    if csv_path is None:
        csv_path = os.path.join(DATA_DIR, "emails.csv")

    records: List[Dict] = []
    skipped = 0

    with open(csv_path, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        header_row = next(reader, None)   # skip CSV header
        for i, row in enumerate(reader):
            if max_rows and len(records) >= max_rows:
                break
            if len(row) < 2:
                skipped += 1
                continue
            raw = row[1]
            try:
                msg = email.message_from_string(raw)
            except Exception:
                skipped += 1
                continue

            body = _extract_plain_text(msg)
            rec = {
                "sender":           _safe_header(msg, "from"),
                "recipients":       _safe_header(msg, "to"),
                "subject":          _safe_header(msg, "subject"),
                "body":             body,
                "date":             _safe_header(msg, "date"),
                "recipient_count":  _count_recipients(msg),
                "attachment_count": _count_attachments(msg),
                "raw_headers":      str(msg.items()),
            }
            records.append(rec)

    print(f"[DataLoader] Loaded {len(records)} emails "
          f"(skipped {skipped} malformed rows).")
    return records


def load_spamassassin(base_dir: Optional[str] = None) -> List[Dict]:
    """
    Load the SpamAssassin Public Corpus (easy_ham, hard_ham, spam_2)
    from raw RFC-822 files into the same structured dict format.
    """
    if base_dir is None:
        base_dir = os.path.join(DATA_DIR, "spamassassin")

    records: List[Dict] = []
    skipped = 0
    for sub in ("easy_ham", "hard_ham", "spam_2"):
        subdir = os.path.join(base_dir, sub)
        if not os.path.isdir(subdir):
            continue
        for fname in sorted(os.listdir(subdir)):
            if fname.startswith("cmds"):
                continue
            fpath = os.path.join(subdir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "rb") as fh:
                    msg = email.message_from_bytes(fh.read())
                records.append({
                    "sender":           _safe_header(msg, "from"),
                    "recipients":       _safe_header(msg, "to"),
                    "subject":          _safe_header(msg, "subject"),
                    "body":             _extract_plain_text(msg),
                    "date":             _safe_header(msg, "date"),
                    "recipient_count":  _count_recipients(msg),
                    "attachment_count": _count_attachments(msg),
                    "raw_headers":      str(msg.items()),
                    "_source":          sub,
                })
            except Exception:
                skipped += 1

    print(f"[DataLoader] Loaded {len(records)} SpamAssassin emails "
          f"(skipped {skipped} malformed files).")
    return records


if __name__ == "__main__":
    emails = load_enron_csv()
    if emails:
        e = emails[0]
        print(f"Sample — From: {e['sender'][:40]}  Subject: {e['subject'][:50]}")
