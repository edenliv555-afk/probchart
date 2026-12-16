"""Keeps live_log/*.csv in a private Hugging Face dataset, so the live record survives Space restarts.
Active only when HF_TOKEN and LOG_REPO are set (on the Space). Locally it does nothing."""
import os
import time
from pathlib import Path

REPO = os.getenv("LOG_REPO")
TOKEN = os.getenv("HF_TOKEN")
_last = {"push": 0.0}


def enabled():
    return bool(REPO and TOKEN)


def pull(dirp: Path):
    if not enabled():
        return
    from huggingface_hub import create_repo, snapshot_download
    dirp.mkdir(parents=True, exist_ok=True)
    try:
        create_repo(REPO, repo_type="dataset", private=True, exist_ok=True, token=TOKEN)
        snapshot_download(repo_id=REPO, repo_type="dataset", token=TOKEN, local_dir=str(dirp), allow_patterns=["*.csv"])
        _last["push"] = time.time()
    except Exception as e:
        print("hfsync pull failed:", e, flush=True)


def push(dirp: Path):
    """Upload only if a CSV changed since the last push."""
    if not enabled() or not dirp.exists():
        return
    newest = max((f.stat().st_mtime for f in dirp.glob("*.csv")), default=0)
    if newest <= _last["push"]:
        return
    from huggingface_hub import upload_folder
    try:
        upload_folder(folder_path=str(dirp), repo_id=REPO, repo_type="dataset", token=TOKEN,
                      allow_patterns=["*.csv"], commit_message="live log update")
        _last["push"] = time.time()
    except Exception as e:
        print("hfsync push failed:", e, flush=True)
