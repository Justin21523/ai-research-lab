# \[Lab 01\] 深層 MLP 梯度流、正規化（BN/LN/RMSNorm & Pre/Post-Norm）與最佳化器動力學實證

- **任務編號**：`01_dl_core` / **T1-1**  
- **執行環境**：Google Colab Tesla T4 (14.56 GB)｜PyTorch `2.14.1+cu130`｜Seed `42`  
- **實驗骨幹**：16 層深層 MLP（`hidden_dim=256`），資料集為 Fashion-MNIST（全量預載至 GPU VRAM）  
- **實驗程式**：`01_dl_core/lab01_mlp_gradient_flow.ipynb`  
- **產物目錄（四件套）**：`MyDrive/ai-research-lab/01_dl_core/lab01_outputs/`

---

## 1\. 核心量化結果總表

### Group 1：初始化、激活函數與 Pre/Post-Norm 殘差對照（1,500 Steps）

| 實驗組 | Val Acc | Val Loss | \$\\rho\_{\\text{init}} \= \|\\nabla W\_1\| / \|\\nabla W\_{16}\|\$ | Init Dead(L16) | 現象歸因 |
| :---- | :---: | :---: | :---: | :---: | :---- |
| `G1_Sigmoid_BadInit` | 10.00% | 2.3026 | `0.00e+00` | 0.0% | 徹底梯度消失，停滯於隨機水準 (\$\\ln 10\$) |
| `G1_Sigmoid_Xavier` | 10.00% | 2.3049 | `4.96e-10` | 0.0% | 16 層 Sigmoid 導數連乘 (\$0.25^{16}\$) 仍徹底消失 |
| `G1_ReLU_Xavier` | 79.93% | 0.7025 | `1.41e+00` | 43.6% | 可收斂，但因未修正 ReLU 減半效應而收斂較慢 |
| `G1_ReLU_Kaiming` | 84.34% | 0.4484 | `7.87e-01` | 43.6% | 維持前／反向變異數，較 Xavier 提升 \+4.41% |
| `G1B_PostLN_Res_NoWU` | 65.32% | 0.9535 | `2.63e+00` | 55.7% | 無 Warmup＋高 LR (`5e-3`) 下初期更新震盪 |
| `G1B_PreLN_Res_NoWU` | **85.84%** | **0.3861** | `3.88e+00` | 0.2% | 無 Warmup 仍穩健收斂，大勝 Post-LN \+20.52% |

### Group 2：正規化 × Batch Size 敏感度（16 層無殘差 ReLU MLP）

| Norm 類型 | BS=128 (2,000 Steps) | BS=4 (1,500 Steps) | 差距 (\$\\Delta\$) |
| :---- | :---: | :---: | :---: |
| `No Norm` | 85.46% | 51.77% | \-33.69% |
| `BatchNorm` | **86.97%** | 12.37% | \-74.60% |
| `LayerNorm` | 85.32% | 10.00% | \-75.32% |
| `RMSNorm` | 86.19% | 19.07% | \-67.12% |

> **干擾變因註記**：`BS=128` 下 BN 最高（86.97%）、RMSNorm 略勝 LN（86.19% vs. 85.32%）。`BS=4` 時 BN 因小批次統計量失真崩潰；而 LN/RMSNorm 同步崩潰係因未隨 Batch Size 調降 `lr=1e-3`（梯度變異數放大 \$32\\times\$ 且無殘差保護，總樣本僅 0.1 Epoch）所致。

### Group 3：最佳化器動力學（固定 `Pre-RMSNorm + Residual`, `wd=0.05`, 3,000 Steps）

| 最佳化器 | Val Acc | Val Loss | Gen Gap | 最終 \$\|\\mathbf{W}\|\_2\$ | Step@85% |
| :---- | :---: | :---: | :---: | :---: | :---: |
| `SGD + Momentum` (`lr=2e-2`) | 80.72% | 0.5637 | \+0.1906 | **0.00** | None |
| `Adam + Coupled L2` (`lr=1e-3`) | 81.16% | 0.5293 | \+0.1688 | **0.42** | None |
| `AdamW Decoupled` (`lr=1e-3`) | **88.28%** | **0.3562** | \+0.1806 | **85.57** | **450** |

---

## 2\. 核心工程洞察與圖表歸檔

1. **Pre-Norm 是深層網路無 Warmup 穩定訓練的關鍵**：在相同 `lr=5e-3` 與無 Warmup 條件下，Pre-LN 較 Post-LN 高出 \+20.52%，直接呼應現代 LLM 全面採用 Pre-RMSNorm 的架構演進。  
2. **耦合 \$L\_2\$ 與解耦 Weight Decay 的本質差異（見 `fig4_optimizer_dynamics.png`）**：  
   - 在高權重衰減（`wd=0.05`）下，`Adam + L2` 將 \$\\lambda\\boldsymbol{\\theta}\$ 混入梯度後被 \$\\sqrt{\\hat{\\mathbf{v}}\_t}\$ 歸一化，形成每步約 \$\\pm\\eta\$ 的強推力，於 500 步內將權重抽乾至 `0.42`；`SGD + Momentum` 則因動量放大效應（\$\\frac{1}{1-\\mu}=10\\times\$）使權重歸零。  
   - 兩者仍能維持 \~81% 準確率，是因為 Pre-RMSNorm 殘差塊權重歸零後自動退化為恆等映射，僅靠 `in_proj + head` 達成單層 MLP 基準；唯有 `AdamW` 解耦衰減保留了全部 16 層的表徵能力（\$\|\\mathbf{W}\|\_2=85.57\$），推升至全實驗最高的 **88.28%**。  
3. **診斷圖表索引**（位於 `01_dl_core/lab01_outputs/`）：  
   - `fig1_grad_norm_profile.png`  
   - `fig2_activation_dist.png`  
   - `fig3_batch_size_sensitivity.png`  
   - `fig4_optimizer_dynamics.png`  
   - `fig5_update_to_data_heatmap.png`