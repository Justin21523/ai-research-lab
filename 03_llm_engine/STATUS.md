# 03\_llm\_engine｜分線進度

最後更新：2026-12-09

## 分線定位

LLM 架構、微調、對齊與推論。

## 對應 Notebook

`LLM-Engine｜架構、微調、對齊與推論`

## 首波任務 Checklist

- [ ] **T3-1**：現代 Transformer 架構（GQA、RoPE、SwiGLU、KV Cache）與 LoRA/QLoRA 顯存基準  
    
  - Deep Research：已完成並同步（03\_llm\_engine/\[DR\]\_20261209\_Transformer\_GQA\_RoPE\_QLoRA.md，含本地 .html 與 Drive 原生 Google Docs）  
  - 相關論文：已完成下載與 MinerU 4.x OCR 轉檔（6 篇，位於 01\_papers\_markdown/）：T3-1\_2017\_Transformer.md、T3-1\_2021\_RoFormer\_RoPE.md、T3-1\_2023\_GQA.md、T3-1\_2021\_LoRA.md、T3-1\_2023\_QLoRA.md、T3-1\_2023\_FlashAttention2.md  
  - Colab Lab：規格已定、待啟動（Lab 01：以 Qwen2.5-3B 為基準模型，包含手刻 GQA+RoPE 單元驗證，以及 Colab L4/T4 R1–R4 推論 KV Cache、BF16 LoRA 與 NF4 QLoRA 顯存／吞吐／PPL／KL-Div 基準）  
  - 核心結論：（尚待 Lab 01 實測驗證並補齊四件套）


- [ ] **T3-2**：SFT 資料工程與小型開源模型（1B–3B）Colab QLoRA 微調實戰  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）


- [ ] **T3-3**：偏好對齊（DPO / ORPO / GRPO）概念與輕量對照實驗  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）


- [ ] **T3-4**：低位元量化精度損耗與 Evals 評測基準（LLM-as-a-Judge）  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）