### AI Research Lab｜總控進度表

最後更新：2026-12-09

#### 目前階段

第 1 波雙軌推進中（`01_dl_core` T1-1 已結案；`03_llm_engine` T3-1 已完成 T4 階段實測，準備切 L4 GPU 補完 R1–R3 收官第 1 波）

#### 各分線總覽

| 分線 | Notebook | 狀態 | 當前任務 | 已完成任務數 |
| :---- | :---- | :---- | :---- | :---- |
| 01\_dl\_core | DL-Core | 🟢 T1-1 結案 | T1-1 Lab 01 已完成（四件套完備）；下一站 T1-2（CNN/ResNet/ViT）待第 1 波雙軌收官後啟動 | 1 |
| 02\_dl\_frontier | DL-Frontier | ⚪ 待啟動 | T2-1：MDP、DQN/PPO 與視覺 XAI（Grad-CAM） | 0 |
| 03\_llm\_engine | LLM-Engine | 🟡 T4 實測完成／待補 L4 | T3-1：Stage A 與 T4 FP16 QLoRA 基準已通過，待切 L4 跑完 R1–R3（BF16 LoRA vs. QLoRA）即結案 | 0 |
| 04\_llm\_apps | LLM-Apps | ⚪ 待啟動 | T4-1：進階 RAG 混合檢索、Reranker 與 RAGAS 評測 | 0 |
| 00\_tools | (共用工具) | 🟢 階段驗證通過 | sync\_lab.sh、fetch\_papers.py、mineru\_ocr\_pipeline.ipynb 全部實測通過（第 1 波 13/13 篇零失敗） | 1 |

#### 跨領域橋接驗收清單

- [ ] RNN/Attention 瓶頸 → Transformer Self-Attention  
- [ ] DRL (PPO) → LLM 後訓練對齊 (RLHF / GRPO)  
- [ ] CNN XAI (Grad-CAM) → LLM 機制可解釋性 (Probing / Activation Steering)

#### 最近同步紀錄

* 2026-12-09（深夜）：`03_llm_engine` T3-1 Lab 01 完成 Colab T4 實測（Stage A RoPE/GQA 驗證通過、Qwen2.5-3B FP16 QLoRA 零 NaN 且實測 VRAM 較理論高 22%–32%）；下一步切 L4 補測 R1–R3 收官第 1 波。  
* 2026-12-09（夜間）：`01_dl_core` T1-1（Lab 01）於 Colab T4 實測結案並產齊四件套（實證 Pre-LN 勝 Post-LN \+20.52%、AdamW 解耦衰減達 88.28% 與 Fig 5 健康更新比例）；下一步切入 `03_llm_engine` T3-1 Lab 01。  
* 2026-12-09（晚間）：第 1 波 13 篇核心論文透過 fetch\_papers.py 全數下載並經 Colab MinerU 4.x 完成 OCR 轉檔（13/13 成功）；同步更新 MASTER\_CHARTER、CONVENTIONS 與雙軌分線 STATUS。  
* 2026-12-09：完成 T1-1 與 T3-1 Deep Research（Commit f6d4338）；建置 sync\_lab.sh、fetch\_papers.py 與 mineru\_ocr\_pipeline.ipynb。  
* 2026-12-07：初始化 Public GitHub 骨架、5 本 Gemini Notebooks、共用 Colab 工具與各分線 STATUS.md。