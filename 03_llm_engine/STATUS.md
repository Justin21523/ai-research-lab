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
  - Colab Lab：T4 階段已完成並產出四件套（03\_llm\_engine/lab01\_gqa\_rope\_qlora\_bench.ipynb，產物存於 MyDrive/ai-research-lab/03\_llm\_engine/lab01\_outputs/）；待切 L4 GPU 補完 R1–R3（BF16 LoRA vs. NF4 QLoRA 與 S=4096 基準）  
  - 核心結論：【T4 階段已驗證】手刻 GQA+RoPE 相對位置誤差 1.60e-13、Qwen2.5-3B KV Cache @1k tokens 精確壓縮 8.0x（36.864 MB）；T4 FP16 QLoRA（R4, GC On）於 S=512/1024/2048 峰值實測顯存 4.25/5.26/7.29 GiB（較純理論高 22%–32%，反映 CUDA 碎片與框架開銷）、吞吐 510–575 tok/s 且全程零 NaN；WikiText-2 子集 NF4+DQ 較 FP16 PPL 偏移 \+9.873%（13.1847 \-\> 14.4864，KL-Div=0.1197）。【待補驗證】L4 BF16 LoRA vs. QLoRA 對照與 S=4096 大詞表 Logits 尖峰。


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