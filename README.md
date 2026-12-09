# AI Research Lab｜雲端混合 AI 研究實驗室

GitHub \+ Google Drive \+ Google Colab \+ Gemini Notebooks \+ Antigravity 的雲端混合 AI 研究實驗室。 最後更新：2026-12-07

## Gemini Notebooks 與研究目錄對照

| Gemini Notebook | 對應目錄 | 範圍 |
| :---- | :---- | :---- |
| `AI-Lab Hub` | `docs/` | 總綱與研究索引（匯入 `MASTER_STATUS.md`、`PLAYBOOK.md`） |
| `DL-Core` | `01_dl_core/` | 神經網路、視覺、序列與生成 |
| `DL-Frontier` | `02_dl_frontier/` | 強化學習與可解釋 AI |
| `LLM-Engine` | `03_llm_engine/` | 架構、微調、對齊與推論 |
| `LLM-Apps` | `04_llm_apps/` | RAG、AI Agents 與多模態系統 |

共用工具：`00_tools/`（Colab OCR 管線）、`shared/`（Colab 啟動與繪圖模組）。

## Google Drive 資料夾分流

```
MyDrive/ai-research-lab/
├── 00_papers_inbox/       # 原始 PDF 收件匣
├── 01_papers_markdown/    # OCR 後的 Markdown 文獻
├── 02_datasets/           # 資料集
└── 03_checkpoints/        # 模型權重與 checkpoints
```

## Colab 一鍵掛載與拉取

```py
from google.colab import drive
drive.mount("/content/drive")

import os
REPO = "https://github.com/Justin21523/ai-research-lab.git"
if not os.path.exists("/content/ai-research-lab"):
    !git clone {REPO} /content/ai-research-lab
else:
    !git -C /content/ai-research-lab pull

import sys
sys.path.insert(0, "/content/ai-research-lab")
from shared.colab_bootstrap import setup_colab_env
paths = setup_colab_env()
print(paths)
```

## 規範

詳見 [docs/CONVENTIONS.md](http://docs/CONVENTIONS.md)、[docs/PLAYBOOK.md](http://docs/PLAYBOOK.md)、[docs/MASTER\_STATUS.md](http://docs/MASTER_STATUS.md)。 本 Repo 為 Public：嚴禁提交 API Key、Token、PDF、資料集與模型權重。