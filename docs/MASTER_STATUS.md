### AI Research Lab｜總控進度表

最後更新：2026-12-10

#### 目前階段

T4 單卡優先推進中（`01_dl_core` 已完成 T1-1 與 T1-2；準備啟動 `01_dl_core` T1-3 序列建模與 Attention 機制，以完成「RNN/Attention 瓶頸 → Transformer Self-Attention」跨領域橋接）

#### 各分線總覽

| 分線 | Notebook | 狀態 | 當前任務 | 已完成任務數 |
| :---- | :---- | :---- | :---- | :---- |
| 01\_dl\_core | DL-Core | 🟢 T1-2 結案 | T1-2（CNN/ResNet/ViT \+ Grad-CAM）已完成（Commit 17f0a09bb8）；下一站 T1-3（RNN/LSTM/GRU 與 Attention 機制） | 2 |
| 02\_dl\_frontier | DL-Frontier | ⚪ 待啟動 | T2-1：MDP、DQN/PPO 與視覺 XAI（已承接 T1-2 Grad-CAM vs. ViT XAI 交棒基準） | 0 |
| 03\_llm\_engine | LLM-Engine | 🟡 T4 階段完成／待補 L4 | T3-1：Stage A 與 T4 FP16 QLoRA 基準已完成（L4 R1–R3 依 T4 優先原則延後補測）；下一站 T3-2（Qwen2.5-3B SFT QLoRA 微調） | 0 |
| 04\_llm\_apps | LLM-Apps | ⚪ 待啟動 | T4-1：進階 RAG 混合檢索、Reranker 與 RAGAS 評測 | 0 |
| 00\_tools | (共用工具) | 🟢 穩定運行中 | sync\_lab.sh、fetch\_papers.py、mineru\_ocr\_pipeline.ipynb 持續支援各波次（累計 21/21 篇 OCR 零失敗） | 1 |

#### 跨領域橋接驗收清單

- [ ] RNN/Attention 瓶頸 → Transformer Self-Attention（準備透過 T1-3 實作完成閉環）  
- [ ] DRL (PPO) → LLM 後訓練對齊 (RLHF / GRPO)  
- [ ] CNN XAI (Grad-CAM) → LLM 機制可解釋性 (Probing / Activation Steering)

#### 最近同步紀錄

* 2026-12-10：`01_dl_core` T1-2（Lab 02）結案並三方同步（Commit 17f0a09bb8），實證 PreAct-ResNet 領先 Tiny-ViT、ConvNeXt 頻寬牆延遲（4.14×）與 ViT 低數據 MAD 塌縮，並建立 Grad-CAM XAI 交棒基準；決議先推進 T1-3 完成序列與 Attention 橋接。  
* 2026-12-09（深夜）：`03_llm_engine` T3-1 Lab 01 完成 Colab T4 實測（Stage A RoPE/GQA 驗證通過、Qwen2.5-3B FP16 QLoRA 零 NaN 且實測 VRAM 較理論高 22%–32%）；L4 補測依 T4 優先策略延後。  
* 2026-12-09（夜間）：`01_dl_core` T1-1（Lab 01）於 Colab T4 實測結案並產齊四件套（實證 Pre-LN 勝 Post-LN \+20.52%、AdamW 解耦衰減達 88.28%）。  
* 2026-12-09（晚間）：第 1 波 13 篇核心論文透過 fetch\_papers.py 全數下載並經 Colab MinerU 4.x 完成 OCR 轉檔（13/13 成功）。  
* 2026-12-07：初始化 Public GitHub 骨架、5 本 Gemini Notebooks、共用 Colab 工具與各分線 STATUS.md。