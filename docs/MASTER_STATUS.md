### AI Research Lab｜總控進度表

最後更新：2026-12-09

#### 目前階段

第 1 波雙軌開工（T1-1 與 T3-1 Deep Research 報告已完成；第 1 波 13 篇核心論文已全數下載並完成 MinerU 4.x OCR 轉檔，準備匯入子 Notebook 並啟動雙軌 Lab 01）

#### 各分線總覽

| 分線 | Notebook | 狀態 | 當前任務 | 已完成任務數 |
| :---- | :---- | :---- | :---- | :---- |
| 01\_dl\_core | DL-Core | 🔵 調研與文獻就緒 | T1-1：DR 報告完成、7 篇核心論文完成 OCR，待匯入 Notebook 與啟動 Lab 01 | 0 |
| 02\_dl\_frontier | DL-Frontier | ⚪ 待啟動 | T2-1：MDP、DQN/PPO 與視覺 XAI（Grad-CAM） | 0 |
| 03\_llm\_engine | LLM-Engine | 🔵 調研與文獻就緒 | T3-1：DR 報告完成、6 篇核心論文完成 OCR，待匯入 Notebook 與啟動 Lab 01 | 0 |
| 04\_llm\_apps | LLM-Apps | ⚪ 待啟動 | T4-1：進階 RAG 混合檢索、Reranker 與 RAGAS 評測 | 0 |
| 00\_tools | (共用工具) | 🟢 階段驗證通過 | sync\_lab.sh、fetch\_papers.py、mineru\_ocr\_pipeline.ipynb 全部實測通過（第 1 波 13/13 篇論文下載與 OCR 零失敗） | 1 |

#### 跨領域橋接驗收清單

- [ ] RNN/Attention 瓶頸 → Transformer Self-Attention  
- [ ] DRL (PPO) → LLM 後訓練對齊 (RLHF / GRPO)  
- [ ] CNN XAI (Grad-CAM) → LLM 機制可解釋性 (Probing / Activation Steering)

#### 最近同步紀錄

* 2026-12-09（晚間）：第 1 波 13 篇核心論文（T1-1 共 7 篇、T3-1 共 6 篇）透過 `fetch_papers.py` 全數下載並經 Colab MinerU 4.x 完成 OCR 轉檔（13/13 成功，已拉回本地 `01_papers_markdown/`）；同步更新 MASTER\_CHARTER、CONVENTIONS 與雙軌分線 STATUS。  
* 2026-12-09：完成 T1-1 與 T3-1 Deep Research（Commit f6d4338）；建置 `sync_lab.sh`、`fetch_papers.py` 與 `mineru_ocr_pipeline.ipynb`；確立 DR 雙份落盤與 `.ipynb`/`.py` 邊界規範。  
* 2026-12-07：初始化 Public GitHub 骨架、5 本 Gemini Notebooks、共用 Colab 工具與各分線 STATUS.md。