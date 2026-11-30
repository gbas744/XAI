"""
Helper: link or copy the Enron emails.csv into code/data/
Run after kagglehub download completes.
"""
import os
import sys
import shutil
import glob

DEST = os.path.join(os.path.dirname(__file__), "data", "emails.csv")

def find_and_link():
    if os.path.exists(DEST):
        print(f"Already exists: {DEST}  ({os.path.getsize(DEST)/(1024*1024):.0f} MB)")
        return

    # Search common kagglehub cache locations
    home = os.path.expanduser("~")
    patterns = [
        os.path.join(home, ".cache", "kagglehub", "**", "emails.csv"),
        os.path.join(home, ".kaggle", "**", "emails.csv"),
        os.path.join(home, "AppData", "**", "kagglehub", "**", "emails.csv"),
    ]

    for pat in patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            src = matches[0]
            print(f"Found: {src}")
            os.makedirs(os.path.dirname(DEST), exist_ok=True)
            # Copy (symlinks unreliable on Windows)
            shutil.copy2(src, DEST)
            print(f"Copied to: {DEST}")
            return

    # Manual fallback
    print("Could not find emails.csv automatically.")
    print("Please copy it to:", DEST)

if __name__ == "__main__":
    find_and_link()
