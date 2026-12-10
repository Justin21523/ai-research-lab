#!/usr/bin/env python3
"""
本地論文批次下載腳本（支援按波次下載 100% Open Access 論文）
下載之 PDF 存於 00_papers_inbox/（不上 Public GitHub）。
用法：
  python3 00_tools/fetch_papers.py              # 預設下載最新波次 (t1-3)
  python3 00_tools/fetch_papers.py --wave all   # 檢查並下載全部已登記論文
"""

import argparse
import time
import urllib.request
from pathlib import Path

INBOX_DIR = Path(__file__).resolve().parent.parent / "00_papers_inbox"

PAPERS_BY_WAVE = {
    "wave1": [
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
    ],
    "t1-2": [
        # --- DL-Core (T1-2: CNN, ResNet, Grad-CAM & ViT Transition) ---
        ("T1-2_2014_VGGNet.pdf", "https://arxiv.org/pdf/1409.1556.pdf"),
        ("T1-2_2015_ResNet.pdf", "https://arxiv.org/pdf/1512.03385.pdf"),
        ("T1-2_2016_ResNet_v2_Identity.pdf", "https://arxiv.org/pdf/1603.05027.pdf"),
        ("T1-2_2016_GradCAM.pdf", "https://arxiv.org/pdf/1610.02391.pdf"),
        ("T1-2_2020_ViT.pdf", "https://arxiv.org/pdf/2010.11929.pdf"),
        ("T1-2_2020_DeiT.pdf", "https://arxiv.org/pdf/2012.12877.pdf"),
        ("T1-2_2021_Swin_Transformer.pdf", "https://arxiv.org/pdf/2103.14030.pdf"),
        ("T1-2_2022_ConvNeXt.pdf", "https://arxiv.org/pdf/2201.03545.pdf"),
    ],
    "t1-3": [
        # --- DL-Core (T1-3: RNN, LSTM/GRU & Seq2Seq Attention) ---
        ("T1-3_2012_RNN_Difficulty_Gradient.pdf", "https://arxiv.org/pdf/1211.5063.pdf"),
        ("T1-3_2014_GRU_Cho.pdf", "https://arxiv.org/pdf/1406.1078.pdf"),
        ("T1-3_2014_Seq2Seq_Sutskever.pdf", "https://arxiv.org/pdf/1409.3215.pdf"),
        ("T1-3_2014_Bahdanau_Attention.pdf", "https://arxiv.org/pdf/1409.0473.pdf"),
        ("T1-3_2015_Luong_Attention.pdf", "https://arxiv.org/pdf/1508.04025.pdf"),
        ("T1-3_2015_LSTM_Odyssey.pdf", "https://arxiv.org/pdf/1503.04069.pdf"),
    ],
}


def download_pdf(filename: str, url: str) -> bool:
    dest = INBOX_DIR / filename
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"⏭️  已存在，跳過：{filename}")
        return True

    print(f"⬇️  下載中：{filename} <- {url}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AI-Research-Lab-PaperFetcher/1.2 (Academic Study)"},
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", default="t1-3", choices=["wave1", "t1-2", "t1-3", "all"])
    args = parser.parse_args()

    if args.wave == "all":
        targets = [p for w in PAPERS_BY_WAVE.values() for p in w]
    else:
        targets = PAPERS_BY_WAVE[args.wave]

    INBOX_DIR.mkdir(parents=True, exist_ok=True)
    ok, fail = 0, 0
    for idx, (fname, url) in enumerate(targets, start=1):
        if download_pdf(fname, url):
            ok += 1
        else:
            fail += 1
        if idx < len(targets):
            time.sleep(2.5)

    print(f"\n📊 [{args.wave}] 下載統計：成功 {ok} 篇 / 失敗 {fail} 篇")


if __name__ == "__main__":
    main()
