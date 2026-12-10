# \[Lab 02\] CNN、Pre-Activation ResNet、ViT 與 ConvNeXt 歸納偏置與 XAI 實證（CIFAR-10）

- **任務編號**：`01_dl_core` / **T1-2**  
- **執行環境**：Google Colab Tesla T4 (14.56 GB)｜PyTorch `2.14.1+cu130`｜AMP FP16｜Seed `42`  
- **程式碼版本**：Git Commit `17f0a09bb84f51d5686301a3cfd97d6519bfb32c`  
- **實驗程式**：`01_dl_core/lab02_cnn_resnet_vit.ipynb`  
- **產物目錄（四件套）**：`MyDrive/ai-research-lab/01_dl_core/lab02_outputs/`

---

## 1\. 核心量化結果總表（等參數量 \~2.7M 對齊）

### Track A（100% 全量 50k, 22 Epochs）與 Track D（10% 小樣本 5k, 40 Epochs）

| 模型架構 | Params | FLOPs | Sec/Ep (100%) | VRAM (100%) | 100% Best Acc | 10% Best Acc | 衰退 (\$\\Delta\$) | 10% GenGap |
| :---- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Plain-CNN-18` | 2.75M | 275.4M | **7.31s** | 1164 MB | 90.52% | 72.44% | \-18.08% | \+0.6275 |
| `PreAct-ResNet` | 2.80M | 278.6M | 8.02s | **1150 MB** | **90.90%** | **75.43%** | **\-15.47%** | \+0.6875 |
| `Tiny-ConvNeXt` | 2.73M | **273.9M** | 33.20s | 2310 MB | 84.01% | 63.49% | \-20.52% | \+0.4696 |
| `Tiny-ViT (Mild)` | 2.69M | 365.7M | 11.62s | 1586 MB | 72.88% | 52.62% | \-20.26% | \+0.2122 |
| `Tiny-ViT (StrongAug)` | 2.69M | 365.7M | — | 1292 MB | — | 49.57% | — | **\-0.4327** |

### Track C：Tiny-ViT Mean Attention Distance (MAD, Pixels)

- **100% Data (50k) Layer Means (L1→L6)**：`[14.02, 14.58, 16.00, 16.14, 15.72, 16.06]`（L1 Head Spread：`12.82px – 14.71px`）  
- **10% Data (5k) Layer Means (L1→L6)**：`[15.89, 16.38, 16.38, 16.32, 16.55, 16.35]`（L1 Head Spread：`15.45px – 16.34px`）

---

## 2\. 核心工程與理論洞察

1. **歸納偏置與小樣本韌性**：在 100% 與 10% 資料量下，`PreAct-ResNet` 分別領先 `Tiny-ViT` 達 **\+18.02%** 與 **\+22.81%**；低數據量下 Pre-activation 殘差亦擴大對 `Plain-CNN-18` 的優勢（+2.99%），驗證卷積平移等變性與恆等路徑的正則化效益。  
2. **理論 FLOPs 與硬體延遲脫鉤**：`Tiny-ConvNeXt` 雖擁有最低 FLOPs（273.9M），但在 T4 上卻比 `PreAct-ResNet` 慢 **4.14×**（33.20s vs. 8.02s/ep）且耗費 2× VRAM，實證 \$7\\times 7\$ Depthwise Conv 算術強度低（Memory-bound）與 `NCHW↔NHWC` 轉置開銷；同時初期 `LayerScale=1e-6` 導致 \$\\rho\_{\\text{init}}=4.04\\times 10^6\$ 且在 \$4\\times 4\$ 低解析度特徵圖產生邊界填充偽影（見 Fig 2、Fig 3）。  
3. **純 ViT 欠擬合與 MAD 相變**：10% 資料下 `Tiny-ViT` 淺層 MAD 鎖死於均勻隨機期望值（\~16px，Head Spread \< 1px），無法自發形成局部頭；導入 DeiT 強增強於 40 Epochs 短排程反而使 Train Loss 飆至 `1.90`（高於 Val Loss `1.47`），印證強增強需配合長排程（300 Epochs），短排程下會誘發欠擬合。  
4. **跨架構 XAI 歸因（銜接 `02_dl_frontier` T2-2）**：Fig 3 顯示 CNN Grad-CAM 精準覆蓋前景主體；ViT 的類別無關 Attention Rollout 易受背景雜訊干擾，而 **Gradient-Weighted Attention** 能有效濾除背景並鎖定關鍵判別 Patch。  
5. **診斷圖表索引**（位於 `01_dl_core/lab02_outputs/`）：`fig1_convergence_curves.png` \~ `fig5_small_sample_stress_test.png`。