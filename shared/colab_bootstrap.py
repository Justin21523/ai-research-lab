"""Colab 共用啟動工具（無重度依賴）。

預設 Repo：https://github.com/Justin21523/ai-research-lab.git
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timezone

DEFAULT_REPO_URL = "https://github.com/Justin21523/ai-research-lab.git"
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/ai-research-lab"
STANDARD_DIRS = ("00_papers_inbox", "01_papers_markdown", "02_datasets", "03_checkpoints")


def _in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def setup_colab_env(drive_root: str = DEFAULT_DRIVE_ROOT) -> dict:
    """檢查 Colab 環境、掛載 Drive、建立 4 個標準資料夾，回傳路徑字典。"""
    if not _in_colab():
        raise RuntimeError("目前不在 Google Colab 環境中，無法掛載 Google Drive。")
    from google.colab import drive

    if not os.path.isdir("/content/drive/MyDrive"):
        drive.mount("/content/drive")
    paths = {"root": drive_root}
    for name in STANDARD_DIRS:
        p = os.path.join(drive_root, name)
        os.makedirs(p, exist_ok=True)
        paths[name] = p
    return paths


def stage_to_local(src_dir: str, dst_dir: str = "/content/local_data") -> str:
    """將資料集從 Drive 複製到 Colab 本機暫存碟，避開 I/O 瓶頸。回傳目標路徑。"""
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"來源資料夾不存在：{src_dir}")
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
    return dst_dir


def _git_hash(cwd: str | None = None) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def save_run_metadata(save_dir: str, config: dict, metrics: dict) -> str:
    """儲存 run_metadata.json（含時間戳記與 Git Commit Hash），回傳檔案路徑。"""
    os.makedirs(save_dir, exist_ok=True)
    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_hash(),
        "config": config,
        "metrics": metrics,
    }
    path = os.path.join(save_dir, "run_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return path
