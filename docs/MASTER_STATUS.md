### AI Research Lab｜總控進度表

最後更新：2026-12-09

#### 目前階段

第 1 波雙軌推進中（`01_dl_core` T1-1 已結案並完備四件套；準備啟動 `03_llm_engine` T3-1 Lab 01）

#### 各分線總覽

| **分線** | **Notebook** | **狀態** | **當前任務** | **已完成任務數** |
| ------ | ------ | ------ | ------ | ------ |
| 01_dl_core | DL-Core | 🟢 T1-1 結案 | T1-1 Lab 01 已完成（四件套完備）；下一站 T1-2（CNN/ResNet/ViT）待第 1 波雙軌收官後啟動 | 1 |
| 02_dl_frontier | DL-Frontier | ⚪ 待啟動 | T2-1：MDP、DQN/PPO 與視覺 XAI（Grad-CAM） | 0 |
| 03_llm_engine | LLM-Engine | 🔵 準備啟動 Lab 01 | T3-1：DR 報告與 6 篇論文已就緒，即將啟動 Qwen2.5-3B 顯存與架構基準實測 | 0 |
| 04_llm_apps | LLM-Apps | ⚪ 待啟動 | T4-1：進階 RAG 混合檢索、Reranker 與 RAGAS 評測 | 0 |
| 00_tools | (共用工具) | 🟢 階段驗證通過 | sync_lab.sh、fetch_papers.py、mineru_ocr_pipeline.ipynb 全部實測通過（第 1 波 13/13 篇零失敗） | 1 |

#### 跨領域橋接驗收清單

* [ ] RNN/Attention 瓶頸 → Transformer Self-Attention
* [ ] DRL (PPO) → LLM 後訓練對齊 (RLHF / GRPO)
* [ ] CNN XAI (Grad-CAM) → LLM 機制可解釋性 (Probing / Activation Steering)

#### 最近同步紀錄

* 2026-12-09（夜間）：`01_dl_core` T1-1（Lab 01）於 Colab T4 實測結案並產齊四件套（實證 Pre-LN 勝 Post-LN +20.52%、AdamW 解耦衰減達 88.28% 與 Fig 5 健康更新比例）；下一步切入 `03_llm_engine` T3-1 Lab 01。
* 2026-12-09（晚間）：第 1 波 13 篇核心論文透過 fetch_papers.py 全數下載並經 Colab MinerU 4.x 完成 OCR 轉檔（13/13 成功）；同步更新 MASTER_CHARTER、CONVENTIONS 與雙軌分線 STATUS。
* 2026-12-09：完成 T1-1 與 T3-1 Deep Research（Commit f6d4338）；建置 sync_lab.sh、fetch_papers.py 與 mineru_ocr_pipeline.ipynb。
* 2026-12-07：初始化 Public GitHub 骨架、5 本 Gemini Notebooks、共用 Colab 工具與各分線 STATUS.md。
