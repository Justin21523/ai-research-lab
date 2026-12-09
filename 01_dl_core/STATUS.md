# 01\_dl\_core｜分線進度

最後更新：2026-12-09

## 分線定位

神經網路基礎、視覺、序列模型與生成模型。

## 對應 Notebook

`DL-Core｜神經網路、視覺、序列與生成`

## 首波任務 Checklist

- [ ] **T1-1**：MLP 反向傳播、梯度消失／爆炸、Norm（BN/LN/RMSNorm）與最佳化器（SGD/AdamW）比較  
    
  - Deep Research：已完成並同步（01\_dl\_core/\[DR\]\_20261209\_MLP\_Gradient\_Flow\_Optimizers.md，含本地 .html 與 Drive 原生 Google Docs）  
  - 相關論文：已完成下載與 MinerU 4.x OCR 轉檔（7 篇，位於 01\_papers\_markdown/）：T1-1\_2010\_Xavier\_Init.md、T1-1\_2015\_Kaiming\_Init.md、T1-1\_2015\_BatchNorm.md、T1-1\_2016\_LayerNorm.md、T1-1\_2019\_RMSNorm.md、T1-1\_2014\_Adam.md、T1-1\_2017\_AdamW.md  
  - Colab Lab：已完成並產出四件套（`01_dl_core/lab01_mlp_gradient_flow.ipynb`、`01_dl_core/[Lab]_01_MLP_Gradient_Flow.md`，圖表與指標存於 `MyDrive/ai-research-lab/01_dl_core/lab01_outputs/`）  
  - 核心結論：實證 16 層 Sigmoid 徹底梯度消失（10%）；Kaiming 較 Xavier 於 ReLU 提升 \+4.41%（84.34%）；無 Warmup 下 Pre-LN 大勝 Post-LN \+20.52%（85.84% vs 65.32%）；標準批次下 BN 最高（86.97%）、RMSNorm 略勝 LN（86.19% vs 85.32%）；高 `wd=0.05` 下 Adam+L2 與 SGD+M 將殘差塊權重抽乾歸零（退化至 \~81%），唯有 AdamW 解耦衰減保持 16 層活性並達全場最高 88.28%。


- [ ] **T1-2**：CNN、ResNet 特徵圖視覺化與 ViT 過渡  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）


- [ ] **T1-3**：RNN / LSTM / GRU 與傳統 Attention 機制（銜接 Transformer）  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）


- [ ] **T1-4**：AE / VAE 潛在空間、GAN 穩定訓練與模式崩潰調參  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）


- [ ] **T1-5**：DDPM / Flow Matching 擴散採樣直覺與 GNN / SSL 補充  
    
  - Deep Research：（待填）  
  - 相關論文：（待填）  
  - Colab Lab：（待填）  
  - 核心結論：（待填）