#!/usr/bin/env python3
"""
本地論文批次下載腳本（第 1 波：DL-Core T1-1 + LLM-Engine T3-1）
僅供本地執行，下載之 PDF 存於 00_papers_inbox/（不上 Public GitHub）。
"""

import time
import urllib.request
from pathlib import Path

INBOX_DIR = Path(__file__).resolve().parent.parent / "00_papers_inbox"

WAVE1_PAPERS = [
    # --- DL-Core (T1-1) ---
    ("T1-1_2010_Xavier_Init.pdf", "https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf"),
    ("T1-1_2015_Kaiming_Init.pdf", "https://arxiv.org/pdf/1502.01852.pdf"),
    ("T1-1_2015_BatchNorm.pdf", "https://arxiv.org/pdf/1502.03167.pdf"),
    ("T1-1_2016_LayerNorm.pdf", "https://arxiv.org/pdf/1607.06450.pdf"),
    ("T1-1_2019_RMSNorm.pdf", "https://arxiv.org/pdf/1910.07467.pdf"),
    ("T1-1_2014_Adam.pdf", "https://arxiv.org/pdf/1412.6980.pdf"),
    ("T1-1_2017_AdamW.pdf", "https://arxiv.org/pdf/1711.05101.pdf"),
    # --- LLM-Engine (T3-1) ---
    ("T3-1_2017_Transformer.pdf", "https://arxiv.org/pdf/1706.03762.pdf"),
    ("T3-1_2021_RoFormer_RoPE.pdf", "https://arxiv.org/pdf/2104.09864.pdf"),
    ("T3-1_2023_GQA.pdf", "https://arxiv.org/pdf/2305.13245.pdf"),
    ("T3-1_2021_LoRA.pdf", "https://arxiv.org/pdf/2106.09685.pdf"),
    ("T3-1_2023_QLoRA.pdf", "https://arxiv.org/pdf/2305.14314.pdf"),
    ("T3-1_2023_FlashAttention2.pdf", "https://arxiv.org/pdf/2307.08691.pdf"),
]


def download_pdf(filename: str, url: str) -> bool:
    dest = INBOX_DIR / filename
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"⏭️  已存在，跳過：{filename}")
        return True

    print(f"⬇️  下載中：{filename} <- {url}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AI-Research-Lab-PaperFetcher/1.0 (Academic Study)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        if not data.startswith(b"%PDF"):
            print(f"❌ 失敗（非合法 PDF 標頭）：{filename}")
            return False
        dest.write_bytes(data)
        print(f"✅ 完成：{filename} ({len(data) / (1024 * 1024):.2f} MB)")
        return True
    except Exception as exc:
        print(f"❌ 下載發生例外 {filename}: {exc}")
        return False


def main() -> None:
    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for idx, (fname, url) in enumerate(WAVE1_PAPERS, start=1):
        if download_pdf(fname, url):
            ok += 1
        else:
            fail += 1
        if idx < len(WAVE1_PAPERS):
            time.sleep(2.5)

    print(f"\n📊 下載統計：成功 {ok} 篇 / 失敗 {fail} 篇")
    print("💡 下一步請執行：./00_tools/sync_lab.sh push-assets")


if __name__ == "__main__":
    main()
