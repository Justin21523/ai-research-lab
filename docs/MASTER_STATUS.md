### AI Research Lab｜總控進度表

最後更新：2026-12-09

#### 目前階段

第 1 波雙軌開工（T1-1 與 T3-1 Deep Research 已完成，準備批次下載論文與 OCR 轉檔）

#### 各分線總覽

| **分線** | **Notebook** | **狀態** | **當前任務** | **已完成任務數** |
| ------ | ------ | ------ | ------ | ------ |
| 01_dl_core | DL-Core | 🔵 調研完成 | T1-1：MLP 梯度流與最佳化器比較（DR 完成，待匯入論文與啟動 Lab 01） | 0 |
| 02_dl_frontier | DL-Frontier | ⚪ 待啟動 | T2-1：MDP、DQN/PPO 與視覺 XAI（Grad-CAM） | 0 |
| 03_llm_engine | LLM-Engine | 🔵 調研完成 | T3-1：Transformer/GQA/RoPE 機制與 QLoRA 顯存基準（DR 完成，待匯入論文與啟動 Lab 01） | 0 |
| 04_llm_apps | LLM-Apps | ⚪ 待啟動 | T4-1：進階 RAG 混合檢索、Reranker 與 RAGAS 評測 | 0 |
| 00_tools | (共用工具) | 🟡 提前啟用 | 已建置 sync_lab.sh、fetch_papers.py 與 MinerU 4.x Colab OCR 骨架 | 0 |

#### 跨領域橋接驗收清單

* [ ] RNN/Attention 瓶頸 → Transformer Self-Attention
* [ ] DRL (PPO) → LLM 後訓練對齊 (RLHF / GRPO)
* [ ] CNN XAI (Grad-CAM) → LLM 機制可解釋性 (Probing / Activation Steering)

#### 最近同步紀錄

* 2026-12-09：完成 T1-1 與 T3-1 Deep Research；建置 `sync_lab.sh`、`fetch_papers.py` 與 `mineru_ocr_pipeline.ipynb`；確立 DR 雙份落盤與 `.ipynb`/`.py` 邊界規範。
* 2026-12-07：初始化 Public GitHub 骨架、5 本 Gemini Notebooks、共用 Colab 工具與各分線 STATUS.md。
