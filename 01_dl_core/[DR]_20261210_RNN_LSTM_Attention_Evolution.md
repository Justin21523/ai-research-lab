# **從 RNN、LSTM/GRU 到 Seq2Seq Attention 的序列建模演進、長程梯度動力學與向 Transformer 的範式橋接**

序列建模架構過去三十餘年的演進，本質上是一場在**長程梯度穩定性**、**記憶表徵容量**與**硬體並行效率**三者之間持續尋求帕累托前沿的理論與系統工程博弈。從 1990 年代 Elman RNN 暴露的循環雅可比矩陣（Recurrent Jacobian）指數級收縮與發散病理  
，到 LSTM 與 GRU 透過門控加法傳輸（Gated Additive Transport）建立常數誤差流（Constant Error Carousel, CEC）以跨越數百至上千個時間步  
，循環架構雖大幅緩解了梯度消失問題，卻仍在 Encoder-Decoder 任務中撞上固定維度 Context Vector 的資訊論瓶頸，並在現代 GPU 上受制於 $O(T)$ 串行依賴而難以發揮矩陣乘法的算力密度  
。  
Bahdanau Additive Attention 與 Luong Multiplicative Attention 的誕生，首次將序列記憶存取從「壓縮為單一隱狀態」解放為「可微分的動態軟對齊查詢」，並直接催生了完全屏棄循環結構的 Transformer Self-Attention  
。Transformer 以 $O(1)$ 串行步數與 $O(1)$ 最大路徑長度徹底釋放了 GPU Tensor Core 的並行訓練吞吐  
，但這場範式轉移並非毫無代價：在長上下文自回歸解碼（Autoregressive Decoding）中，無壓縮保留所有歷史 Token 的 KV Cache 呈現 $O(T)$ 記憶體膨脹，使現代 LLM 在 128K–256K 上下文下遭遇嚴峻的 HBM 頻寬與容量牆  
。  
近年來，Linear Attention 與選擇性狀態空間模型（Selective SSM，如 Mamba 與 Mamba-2）透過結構化狀態空間對偶（Structured State Space Duality, SSD），試圖以固定大小的矩陣狀態重新融合「Transformer 級並行訓練」與「RNN 級常數記憶體推論」  
。然而，理論與實證研究也明確劃出了固定狀態壓縮的表達下界——在精確複製與上下文關聯檢索任務上，純狀態空間模型仍落後於具備無損隨機檢索能力的 Softmax Attention，進而推動了以 Jamba 為代表的 Hybrid Transformer-SSM 引擎成為超長上下文系統的主流工程折衷  
。本報告將依序完成上述五大面向的嚴格數學推導、硬體架構對比，並提出一套可在單張 Google Colab T4（16 GB）於 8–10 分鐘內完成驗證的兩階段對照實驗規格（Lab 03）及關鍵參考文獻總覽。

## **一、RNN 隨時間反向傳播（BPTT）與梯度病理分析**

### **1.1 Elman RNN 的前向狀態動力學與 BPTT 梯度連乘推導**

考慮標準 Elman Simple Recurrent Network（SRN）  
，給定輸入序列 \$\\{x\_1, x\_2, \\dots, x\_T\\}\$，其中 ${x}_{t}\in {R}^{{d}_{x}}$，隱藏狀態 ${h}_{t}\in {R}^{{d}_{h}}$ 依循下列離散時間非線性動力系統演化：

${a}_{t}={W}_{hh}{h}_{t-1}+{W}_{xh}{x}_{t}+b,{h}_{t}=\tanh ({a}_{t})$  
其中 ${W}_{hh}\in {R}^{{d}_{h}\times {d}_{h}}$ 為循環權重矩陣，${W}_{xh}\in {R}^{{d}_{h}\times {d}_{x}}$ 為輸入投影矩陣，$b\in {R}^{{d}_{h}}$ 為偏置向量，初始狀態 ${h}_{0}$ 通常設為零向量或可學習參數  
。設每個時間步的任務損失為 \$\\mathcal{L}\_t \= \\ell(\\hat{y}\_t, y\_t)\$，總損失為 $L=\sum\limits_{t=1}^{T}{L}_{t}$  
。將循環網路沿時間展開（Unrolling）為深度為 $T$ 且權重共享的前饋計算圖，透過隨時間反向傳播（Backpropagation Through Time, BPTT）求取第 $T$ 步損失 ${L}_{T}$ 對共享循環權重 ${W}_{hh}$ 的全導數  
。  
由於 ${W}_{hh}$ 在時間步 \$k \= 1, 2, \\dots, T\$ 皆直接參與 ${h}_{k}$ 的計算，且 ${h}_{k}$ 透過後續狀態轉移間接影響 ${h}_{T}$，依據多變數鏈式法則（展開為 Pascanu et al. 所採用的乘積和形式）  
：

$\frac{\partial {L}_{T}}{\partial {W}_{hh}}=\sum\limits_{k=1}^{T}\frac{\partial {L}_{T}}{\partial {h}_{T}}\frac{\partial {h}_{T}}{\partial {h}_{k}}\frac{{\partial }^{+}{h}_{k}}{\partial {W}_{hh}}=\sum\limits_{k=1}^{T}\frac{\partial {L}_{T}}{\partial {h}_{T}}\left({\prod\limits_{j=k+1}^{T}\frac{\partial {h}_{j}}{\partial {h}_{j-1}}}\right)\frac{{\partial }^{+}{h}_{k}}{\partial {W}_{hh}}$  
此處須嚴格區分全導數與局部顯式偏導數：$\frac{{\partial }^{+}{h}_{k}}{\partial {W}_{hh}}$ 表示將 ${h}_{k-1}$ 視為常數時，${h}_{k}$ 對第 $k$ 步出現的 ${W}_{hh}$ 之直接偏導數（不向更早時間步展開）；而乘積項 $\frac{\partial {h}_{T}}{\partial {h}_{k}}=\prod\limits_{j=k+1}^{T}{J}_{j}$ 則代表誤差訊號由時間步 $T$ 回傳至 $k$ 的跨時域傳輸算子（當 $k=T$ 時空乘積定義為單位矩陣 ${I}_{{d}_{h}}$）  
。  
將上述張量表達式寫為工程實作中標準的矩陣梯度形式：令單步循環雅可比矩陣（Recurrent Jacobian）為  
\$\$J\_j \\triangleq \\frac{\\partial h\_j}{\\partial h\_{j-1}} \= \\frac{\\partial h\_j}{\\partial a\_j} \\frac{\\partial a\_j}{\\partial h\_{j-1}} \= \\operatorname{diag}\\\!\\big(\\tanh'(a\_j)\\big) W\_{hh} \= \\operatorname{diag}\\\!\\left(1 \- h\_j^{\\odot 2}\\right) W\_{hh}\$\$  
其中 $\odot$ 為 Hadamard 逐元素乘積。定義回傳至第 $k$ 步預激活（Pre-activation）${a}_{k}$ 的伴隨向量（Adjoint Vector）\$\\delta\_k \\triangleq \\left(\\frac{\\partial \\mathcal{L}\_T}{\\partial a\_k}\\right)^\\top \\in \\mathbb{R}^{d\_h}\$，其反向遞推關係為：  
\$\$\\delta\_T \= \\operatorname{diag}\\\!\\left(1 \- h\_T^{\\odot 2}\\right) \\nabla\_{h\_T} \\mathcal{L}\_T, \\qquad \\delta\_k \= \\operatorname{diag}\\\!\\left(1 \- h\_k^{\\odot 2}\\right) W\_{hh}^\\top \\delta\_{k+1} \= \\operatorname{diag}\\\!\\left(1 \- h\_k^{\\odot 2}\\right) \\left(\\prod\_{j=k+1}^{T} J\_j\\right)^\\top \\nabla\_{h\_T} \\mathcal{L}\_T\$\$  
於是 ${L}_{T}$ 對 ${W}_{hh}$ 的梯度矩陣可寫為各時間步外積之累加：

${\nabla }_{{W}_{hh}}{L}_{T}=\sum\limits_{k=1}^{T}{\delta }_{k}{h}_{k-1}^{\top }$  
若考慮總損失 $L=\sum\limits_{t=1}^{T}{L}_{t}$，則為雙重加總 ${\nabla }_{{W}_{hh}}L=\sum\limits_{t=1}^{T}\sum\limits_{k=1}^{t}\frac{\partial {L}_{t}}{\partial {h}_{t}}\left({\prod\limits_{j=k+1}^{t}{J}_{j}}\right)\frac{{\partial }^{+}{h}_{k}}{\partial {W}_{hh}}$。無論單步或總損失，學習時間間隔為 $\Delta t=T-k$ 的長程依賴，其核心決定因素皆落在長程雅可比連乘積 $\prod\limits_{j=k+1}^{T}{J}_{j}$ 的數值尺度行為  
。

### **1.2 循環雅可比矩陣的譜半徑、奇異值上界與吸引子張力**

為嚴格刻畫連乘積 \$\\frac{\\partial h\_T}{\\partial h\_k} \= \\prod\_{j=k+1}^{T} \\operatorname{diag}\\\!\\big(\\sigma'(a\_j)\\big) W\_{hh}\$ 導致梯度消失（Vanishing Gradients）與梯度爆炸（Exploding Gradients）的條件，須分別檢視線性漸近與非線性有限時域兩種框架  
。  
在線性特例中，將激活函數退化為恆等映射 $\sigma (z)=z$，則跨時域雅可比簡化為矩陣冪次 $\frac{\partial {h}_{T}}{\partial {h}_{k}}={W}_{hh}^{T-k}$  
。設 ${W}_{hh}$ 的譜半徑為 $\rho ({W}_{hh})=\max\limits_{i}|{\lambda }_{i}({W}_{hh})|$。由 Gelfand 譜半徑公式 \$\\lim\_{m \\to \\infty} \\\|W\_{hh}^m\\\|\_2^{1/m} \= \\rho(W\_{hh})\$ 與冪迭代法（Power Iteration）可知  
：當 $\rho ({W}_{hh})<1$ 時，${W}_{hh}^{T-k}$ 隨 $T-k\rightarrow \infty$ 以指數速率收斂至零矩陣，長程梯度分量徹底消失；反之，當 $\rho ({W}_{hh})>1$ 時，誤差向量沿主特徵方向的分量將以 $\Theta \left({\rho ({W}_{hh}{)}^{T-k}}\right)$ 指數發散  
。  
在一般非線性情形下，對角矩陣 \$D\_j \\triangleq \\operatorname{diag}\\\!\\big(\\sigma'(a\_j)\\big)\$ 隨時間與輸入動態變化，各步 ${J}_{j}={D}_{j}{W}_{hh}$ 不再可交換，單憑 ${W}_{hh}$ 的特徵值譜半徑已無法提供嚴格的有限步上界——尤其當 ${W}_{hh}$ 為非正規矩陣（Non-normal Matrix）時，即使 $\rho ({W}_{hh})<1$，其最大奇異值 \$\\sigma\_{\\max}(W\_{hh}) \= \\\|W\_{hh}\\\|\_2\$ 仍可能大於 1 而引起顯著的瞬態放大。Pascanu et al.（2013）遂改以矩陣誘導 ${L}_{2}$ 範數（即最大奇異值）進行一般化推導  
。令激活函數導數上界為 \$\\gamma \\triangleq \\sup\_{z \\in \\mathbb{R}} \|\\sigma'(z)\|\$，對 $\tanh$ 而言 $\gamma =1$（於 $z=0$ 取得），對 Logistic Sigmoid 而言 $\gamma =\frac{1}{4}$  
。依據算子範數的次乘性（Sub-multiplicativity）：  
\$\$\\left\\\| \\frac{\\partial h\_T}{\\partial h\_k} \\right\\\|\_2 \= \\left\\\| \\prod\_{j=k+1}^{T} D\_j W\_{hh} \\right\\\|\_2 \\le \\prod\_{j=k+1}^{T} \\\|D\_j\\\|\_2 \\, \\\|W\_{hh}\\\|\_2 \\le \\Big(\\gamma \\cdot \\sigma\_{\\max}(W\_{hh})\\Big)^{T-k}\$\$  
由此不等式直接推得兩條核心界線  
。首先，**梯度消失的充分條件**為 ${\sigma }_{\max\limits_{}}({W}_{hh})<\frac{1}{\gamma }$（即對 $\tanh$ 為 ${\sigma }_{\max\limits_{}}({W}_{hh})<1$，對 Sigmoid 為 ${\sigma }_{\max\limits_{}}({W}_{hh})<4$）；令 $\eta =\gamma \cdot {\sigma }_{\max\limits_{}}({W}_{hh})<1$，則長程雅可比範數必受限於 ${\eta }^{T-k}$，遠距誤差訊號隨時間跨度 $T-k$ 指數衰減至零，使總梯度 ${\nabla }_{{W}_{hh}}{L}_{T}$ 完全被近距分量主導，模型喪失學習長程關聯的能力  
。其次，取逆否命題即得**梯度爆炸的必要條件**為 ${\sigma }_{\max\limits_{}}({W}_{hh})>\frac{1}{\gamma }$（$\tanh$ 須大於 1，Sigmoid 須大於 4）  
。該條件僅為必要而非充分：若隱藏單元落入激活函數飽和區（$|{a}_{j}|\gg 1$ 使 \$\\\|D\_j\\\|\_2 \\ll \\gamma\$），或相鄰時間步雅可比的奇異向量方向彼此正交抵銷，實際乘積範數仍可能不發散甚至收縮  
。  
從動力系統視角進一步剖析，Bengio et al.（1994）與 Pascanu et al.（2013）指出了一項更深層的結構性張力  
：若 RNN 需要在雜訊干擾下穩健地鎖存（Robustly Latch）長期記憶位元，狀態軌跡必須落入雙曲吸引子（Hyperbolic Attractor）的吸引域內部，這要求局部雅可比的所有特徵值嚴格位於單位圓內——然而這恰恰保證了梯度指數消失  
。反之，為了維持梯度不衰減，訓練過程必須將系統推向不同吸引域的分岔邊界（Bifurcation Boundary）附近；一旦參數更新跨越分岔邊界，誤差曲面上沿主特徵方向 $v$ 的梯度與局部曲率將同步以 $\geq C{\alpha }^{t}$（$\alpha >1$）急劇暴增，形成近乎垂直的高曲率「懸崖（High-curvature Wall）」  
。這說明 Vanilla RNN 的長程訓練困境源於乘法遞迴動力學的內在病理，而非單純的權重初始化不良。

### **1.3 Gradient Clipping 與 Truncated BPTT 的穩定性機制與代價**

在不改動循環單元結構的前提下，工程上主要仰賴兩項機制來抑制上述梯度病理。  
針對高曲率懸崖引發的參數飛躍，Pascanu et al.（2013）提出**梯度範數截斷（Gradient Norm Clipping）**：當整體梯度向量 $g={\nabla }_{\theta }L$ 的 ${L}_{2}$ 範數超過閾值 $\tau >0$ 時，對其執行等比例縮放  
：  
\$\$\\tilde{g} \= \\begin{cases} \\dfrac{\\tau}{\\\|g\\\|\_2} \\, g, & \\text{if } \\\|g\\\|\_2 \> \\tau \\\\\[6pt\] g, & \\text{otherwise} \\end{cases}\$\$  
從幾何上看，當參數軌跡撞擊誤差曲面上的高曲率懸崖時，梯度方向 \$g / \\\|g\\\|\_2\$ 仍大致指向正確的局部下降方向，唯獨更新步長 \$\\\|\\eta g\\\|\_2\$ 因局部曲率爆炸而將參數彈射出原本的收斂盆地  
。相較於 Mikolov 早期採用的逐元素截斷會扭曲梯度方向，範數截斷精確保留了原始下降方向，並將單步參數位移上限約束在 $\eta \tau$，使優化器得以沿懸崖邊緣平穩滑行  
。其代價與侷限在於：第一，它**僅能防範梯度爆炸，無法緩解梯度消失**；第二，閾值 $\tau$ 需依任務調整（Pascanu 經驗法則建議設為穩定更新期平均梯度範數的 0.5 至 10 倍，過小會拖慢收斂，過大則不足以阻擋懸崖震盪）  
。  
針對超長序列的記憶體與反向深度限制，Williams 與 Peng（1990）提出**截斷隨時間反向傳播（Truncated BPTT, $TBPTT({k}_{1},{k}_{2})$）**：每前向推進 ${k}_{1}$ 步，便執行一次僅向回追溯 ${k}_{2}$ 步的反向傳播  
。現代深度學習框架中最常見的分塊實作為 ${k}_{1}={k}_{2}=K$：前向計算保留並延續隱藏狀態 ${h}_{t-K}$，但在計算圖邊界執行 .detach() 截斷梯度回傳  
。其截斷梯度估計為：

$\widehat{{\nabla }_{{W}_{hh}}{L}_{T}}=\sum\limits_{k=\max\limits_{}(1,T-{k}_{2}+1)}^{T}{\delta }_{k}{h}_{k-1}^{\top }$  
在系統面，TBPTT 將反向傳播所需的激活值顯存由 $O(T{d}_{h})$ 降為 $O({k}_{2}{d}_{h})$，同時將雅可比連乘長度硬性鎖定於至多 ${k}_{2}$ 步，大幅降低爆炸風險並支援串流式線上更新  
。然而其理論代價相當沉重：Tallec 與 Ollivier（2017）指出，強制丟棄跨度超過 ${k}_{2}$ 的梯度項會使 $\widehat{{\nabla }_{\theta }L}$ 成為**有偏梯度估計（Biased Estimator）**，直接破壞隨機梯度下降（SGD）的理論收斂保證；若關鍵因果依賴跨度超出 ${k}_{2}$，模型在梯度歸因上將完全失明  
。即便後續提出的 ARTBP（Anticipated Reweighted Truncated Backpropagation）透過隨機採樣截斷點並於未截斷步乘上逆機率補償因子 $\frac{1}{1-{c}_{t}}$ 來恢復無偏性，仍必須以顯著增加的梯度估計變異數（Variance）作為交換代價  
。

## **二、門控循環架構（LSTM 與 GRU）的記憶動力學**

### **2.1 LSTM 三門結構、細胞狀態加法傳輸與精確四項雅可比推導**

Hochreiter 與 Schmidhuber（1997）洞察到 Vanilla RNN 梯度消失的根源在於每步對狀態進行「乘法覆寫」——反覆乘以同一個權重矩陣並穿過壓縮非線性必然導致指數縮放  
。其核心解方是建立一條獨立於外部隱藏狀態的內部記憶軌道——細胞狀態（Cell State ${c}_{t}$），透過自連接權重釘定為 1.0 的線性加法器構成**常數誤差流（Constant Error Carousel, CEC）**  
。然而，1997 年原始 LSTM 並無遺忘門，在缺乏顯式重置邊界的連續序列中，${c}_{t}$ 會無止盡累積並導致輸出壓縮函數飽和  
。Gers、Schmidhuber 與 Cummins（2000）遂補入自適應遺忘門（Forget Gate ${f}_{t}$），確立了現代標準 Vanilla LSTM 的完整方程式  
：  
\$\$f\_t \= \\sigma(W\_{xf} x\_t \+ W\_{hf} h\_{t-1} \+ b\_f) \\qquad (\\text{Forget Gate}) \\\\ i\_t \= \\sigma(W\_{xi} x\_t \+ W\_{hi} h\_{t-1} \+ b\_i) \\qquad (\\text{Input Gate}) \\\\ o\_t \= \\sigma(W\_{xo} x\_t \+ W\_{ho} h\_{t-1} \+ b\_o) \\qquad (\\text{Output Gate}) \\\\ \\tilde{c}\_t \= \\tanh(W\_{xc} x\_t \+ W\_{hc} h\_{t-1} \+ b\_c) \\qquad (\\text{Candidate Cell State}) \\\\ c\_t \= f\_t \\odot c\_{t-1} \+ i\_t \\odot \\tilde{c}\_t \\qquad (\\text{Additive Cell Update})\$\$

${h}_{t}={o}_{t}\odot \tanh ({c}_{t})(GatedHiddenReadout)$  
許多簡化導論在解釋 LSTM 梯度流動時，常將各門控視為固定常數而僅寫出直接路徑 \$\\frac{\\partial c\_t}{\\partial c\_{t-1}} \\approx \\operatorname{diag}(f\_t)\$  
。欲精確分析 LSTM 的長程動力學與殘留爆炸風險，必須展開**完整的全雅可比矩陣**。在不含 Peephole 連接的標準 LSTM 中（將 ${o}_{t-1}$ 視為相對於 ${c}_{t-1}$ 固定），前一步隱藏狀態 ${h}_{t-1}={o}_{t-1}\odot \tanh ({c}_{t-1})$ 同時輸入至 ${f}_{t}$、${i}_{t}$ 與 ${\tilde{c}}_{t}$  
。依據多變數鏈式法則展開（該四項解析解與有限差分數值雅可比之最大絕對誤差為 $1.37\times 1{0}^{-10}$）  
，可得：  
\$\$\\frac{\\partial c\_t}{\\partial c\_{t-1}} \= \\underbrace{\\operatorname{diag}(f\_t)}\_{\\text{直接 CEC 加法通道}} \+ \\Big\[ \\underbrace{\\operatorname{diag}\\\!\\big(c\_{t-1} \\odot f\_t \\odot (1 \- f\_t)\\big) W\_{hf}}\_{\\text{經由 Forget Gate 之間接項}} \+ \\underbrace{\\operatorname{diag}\\\!\\big(\\tilde{c}\_t \\odot i\_t \\odot (1 \- i\_t)\\big) W\_{hi}}\_{\\text{經由 Input Gate 之間接項}} \+ \\underbrace{\\operatorname{diag}\\\!\\big(i\_t \\odot (1 \- \\tilde{c}\_t^{\\odot 2})\\big) W\_{hc}}\_{\\text{經由 Candidate 之間接項}} \\Big\] \\operatorname{diag}\\\!\\Big(o\_{t-1} \\odot \\big(1 \- \\tanh^2(c\_{t-1})\\big)\\Big)\$\$  
這條精確的四項展開式完整揭露了 LSTM 的記憶優勢與邊界弱點。在直接項方面，相較於 Elman RNN 的 \$J\_j \= \\operatorname{diag}(1 \- h\_j^{\\odot 2}) W\_{hh}\$ 每步強制施加稠密矩陣乘法與 $\tanh$ 壓縮，LSTM 第一項 \$\\operatorname{diag}(f\_t)\$ 為**純對角、無稠密權重乘積、且無 $\tanh$ 壓縮**的逐元素傳輸通道  
。當網路學得在記憶保持區間維持 ${f}_{t}\approx 1$，多步連乘積 \$\\prod\_{j=k+1}^T \\operatorname{diag}(f\_j) \\approx I\$，誤差訊號即可幾乎無損地跨越上千個時間步  
；同時各維度 \$m \\in \\{1, \\dots, d\_h\\}\$ 具備獨立的遺忘係數 ${f}_{t,m}\in (0,1)$，容許不同通道並行編碼長短各異的時間尺度  
。在間接項方面，雖然直接項因 ${f}_{t,m}\leq 1$ 而絕不會爆炸  
，但後三項仍乘上了稠密權重矩陣 ${W}_{hf},{W}_{hi},{W}_{hc}$，且第二項直接乘上不受限幅的 ${c}_{t-1}$；當 ${c}_{t-1}$ 幅值過大或權重範數膨脹時，整體雅可比範數仍可能突破 1 而誘發梯度爆炸，故實務訓練 LSTM 依然須配合 Gradient Clipping（例如 Arjovsky et al. 在長記憶基準中將 LSTM 梯度範數截斷於 1）  
。  
更重要的是，LSTM 並未在數學上免疫於梯度消失；一旦觸及特定邊界條件，長程梯度仍會迅速衰減。第一種邊界條件是**遺忘門低值飽和（${f}_{t}\rightarrow 0$）**：若通道長期處於 ${f}_{t,m}\approx \varepsilon \ll 1$，直接通道在 $L$ 步後將以 ${\varepsilon }^{L}$ 指數歸零，且 Sigmoid 導數 ${f}_{t}(1-{f}_{t})\rightarrow 0$ 會同步切斷回傳至 ${W}_{hf}$ 的梯度，使該通道陷入難以重新開啟的鎖死狀態。第二種是**零偏置初始化陷阱與時間尺度失配**：若將偏置初始化為 ${b}_{f}=0$，當輸入與隱狀態初始均值為 0 時，訓練初期 ${f}_{t}\approx \sigma (0)=0.5$，經過 50 步後直接通道梯度便衰減至 $0.{5}^{50}\approx 8.88\times 1{0}^{-16}$（跌破雙精度浮點數機器精度）；即便採用 Gers et al.（2000）與 Jozefowicz et al.（2015）推薦的 ${b}_{f}=1$ 初始化  
，初期 ${f}_{t}\approx \sigma (1)\approx 0.7311$，在 100 步跨度下仍會衰減至 $0.731{1}^{100}\approx 2.5\times 1{0}^{-14}$  
。針對極長依賴，Tallec 與 Ollivier（2018）從連續時間形變不變性（Time-Warping Invariance）公理推導出門控值 $1-{f}_{t}$ 對應特徵遺忘時間常數 $\tau =\frac{1}{1-{f}_{t}}$，並提出 **Chrono Initialization**——依預期依賴上限 ${T}_{\max\limits_{}}$ 採樣 \$b\_f \\sim \\log\\\!\\big(\\mathcal{U}\[1, T\_{\\max} \- 1\]\\big)\$ 並配對設定 ${b}_{i}=-{b}_{f}$  
。此配對不僅讓長程通道初期即具備 ${f}_{t}\approx 1-\frac{1}{{T}_{\max\limits_{}}}$ 的高穿透率，更因輸入與遺忘比率滿足 $\frac{\sigma (-{b}_{f})}{1-\sigma ({b}_{f})}=1$ 而自動將長序列下的細胞幅值 $|{c}_{t}|$ 約束於有界區間  
。第三種邊界條件則發生於**輸出讀出端飽和**：即便細胞通道內部 $\frac{\partial {c}_{T}}{\partial {c}_{k}}\approx I$，第 $T$ 步誤差梯度必須先穿過 \$\\frac{\\partial h\_T}{\\partial c\_T} \= \\operatorname{diag}\\\!\\big(o\_T \\odot (1 \- \\tanh^2(c\_T))\\big)\$ 才能注入細胞軌道；若反覆寫入使 $|{c}_{T}|\gg 1$ 導致 $1-{\tanh }^{2}({c}_{T})\rightarrow 0$，或輸出門關閉（${o}_{T}\rightarrow 0$），梯度將在進入高速通道前即遭截斷  
。

### **2.2 GRU 記憶動力學、參數量與狀態耦合特性對比**

為簡化 LSTM 的四組權重矩陣並縮減計算與記憶體開銷，Cho et al.（2014）提出、並由 Chung et al.（2014）進行系統實證評估的門控循環單元（Gated Recurrent Unit, GRU），移除了獨立的細胞狀態 ${c}_{t}$ 與輸出門 ${o}_{t}$，僅保留重設門（Reset Gate ${r}_{t}$）與更新門（Update Gate ${z}_{t}$）兩組門控  
：  
\$\$z\_t \= \\sigma(W\_{xz} x\_t \+ U\_{hz} h\_{t-1} \+ b\_z) \\qquad (\\text{Update Gate}) \\\\ r\_t \= \\sigma(W\_{xr} x\_t \+ U\_{hr} h\_{t-1} \+ b\_r) \\qquad (\\text{Reset Gate}) \\\\ \\tilde{h}\_t \= \\tanh\\\!\\Big(W\_{xh} x\_t \+ U\_{hh} \\big(r\_t \\odot h\_{t-1}\\big) \+ b\_h\\Big)\$\$

${h}_{t}=(1-{z}_{t})\odot {h}_{t-1}+{z}_{t}\odot {\tilde{h}}_{t}$  
工程實作時須留意文獻與主流框架的符號慣例差異：Cho 與 Chung 原論文採 ${h}_{t}=(1-{z}_{t})\odot {h}_{t-1}+{z}_{t}\odot {\tilde{h}}_{t}$（${z}_{t}\rightarrow 0$ 表示保留舊記憶），且計算 ${U}_{hh}({r}_{t}\odot {h}_{t-1})$  
；而 PyTorch 的 nn.GRU 則將更新門角色對調為 ${h}_{t}=(1-{z}_{t})\odot {\tilde{h}}_{t}+{z}_{t}\odot {h}_{t-1}$（${z}_{t}\rightarrow 1$ 表示保留舊記憶），並改寫為 ${r}_{t}\odot ({U}_{hh}{h}_{t-1}+{b}_{hh})$ 以利將三組循環矩陣乘法融合為單次大型 GEMM，Chung et al. 已驗證兩種重設門乘法順序在實證上表現等價  
。  
下表嚴格對比 Vanilla RNN、GRU 與 LSTM 的參數量（含理論單偏置與 PyTorch bias\_ih \+ bias\_hh 雙偏置計數）、單步 GEMM 運算量及狀態耦合機制  
：

| 比較維度 | Vanilla RNN（Elman） | GRU | Standard LSTM |
| :---- | :---- | :---- | :---- |
| 門控數量與內部狀態 | 0 門；單一狀態 ${h}_{t}$ | 2 門（${r}_{t},{z}_{t}$）；單一耦合狀態 ${h}_{t}$ | 3 門（${f}_{t},{i}_{t},{o}_{t}$）；雙狀態 $({c}_{t},{h}_{t})$ |
| 理論參數量（單偏置） | ${d}_{h}({d}_{x}+{d}_{h}+1)$ | $3{d}_{h}({d}_{x}+{d}_{h}+1)$ | $4{d}_{h}({d}_{x}+{d}_{h}+1)$ |
| 實例：${d}_{x}=2,{d}_{h}=128$（理論 / PyTorch） | 16,768 / 16,896 | 50,304 / 50,688 | 67,072 / 67,584 |
| 實例：${d}_{x}=128,{d}_{h}=256$（理論 / PyTorch） | 98,560 / 98,816 | 295,680 / 296,448 | 394,240 / 395,264 |
| 單步前向 GEMM FLOPs（Batch $B$） | $\approx 2B{d}_{h}({d}_{x}+{d}_{h})$ | $\approx 6B{d}_{h}({d}_{x}+{d}_{h})$（LSTM 之 75%） | $\approx 8B{d}_{h}({d}_{x}+{d}_{h})$ |
| 遺忘與寫入耦合性 | 無門控（強制完全覆寫） | 嚴格凸組合互補（$1-{z}_{t}$ 與 ${z}_{t}$） | 獨立控制（${f}_{t}$ 與 ${i}_{t}$ 可同時開關） |
| 記憶暴露與屏蔽（Output Shielding） | 完全暴露 | 完全暴露（僅以 ${r}_{t}$ 過濾候選讀取） | 透過 ${o}_{t}$ 選擇性屏蔽內部 ${c}_{t}$ |

從記憶動力學視角審視 GRU 與 LSTM 的結構性取捨，核心差異體現在「凸組合自動界定」與「狀態暴露屏蔽」兩大特性。首先，GRU 強制令舊狀態保留權重與新候選寫入權重之和為 1（概念上呼應 Greff et al. 探討的 Coupled Input and Forget Gate, CIFG-LSTM 變體）  
，使當 ${h}_{t-1}$ 與 ${\tilde{h}}_{t}$ 均位於 $(-1,1)$ 時，${h}_{t}$ 自動保持有界，從根本上避免狀態無界發散，也不必在輸出端再施加一次 $\tanh$ 壓縮  
；相對地，LSTM 允許 ${f}_{t}\approx 1$ 與 ${i}_{t}\approx 1$ 同時開啟，賦予單元無損線性累加的能力，代價是須依賴輸出 $\tanh$ 與遺忘門重置來防止飽和  
。其次，LSTM 將「長期內部記憶 ${c}_{t}$」與「當前對外工作狀態 ${h}_{t}$」解耦——即便 ${c}_{t-1}=0.8$ 保存了重要遠距語義，只要 ${o}_{t}=0.2$，該單元便可靜默存儲資訊而不干擾當前步預測或下一步門控計算  
；反觀 GRU 將整個狀態 ${h}_{t}$ 毫無保留地暴露給輸出層與所有門控，僅能依靠重設門 ${r}_{t}$ 在生成候選狀態 ${\tilde{h}}_{t}$ 時暫時忽略歷史（當 ${r}_{t}\approx 0$ 時相當於重新讀取序列首字）  
。  
在大規模實證表現上，學界證據顯示兩者並無絕對勝負。Chung et al.（2014）在複調音樂與 TIMIT 語音建模上指出，GRU 與 LSTM 皆大幅優於傳統 $\tanh$ RNN，且兩者整體效能相近  
；Jozefowicz et al.（2015）透過架構搜尋系統性評估了 LSTM、GRU、單門消融變體及演化搜尋架構（MUT1–MUT3），發現 GRU 在多數任務上略勝預設零偏置的 LSTM，但只要替 LSTM 補上 ${b}_{f}=1$ 的遺忘門偏置，LSTM 便能抹平甚至反超差距（尤其在 Penn Treebank 語言建模結合 Dropout 時表現領先）  
；Greff et al.（2017）歷經 5,400 次超參數搜尋對 8 種 LSTM 變體執行消融研究，證實遺忘門與輸出激活函數是不可移除的關鍵元件，而 CIFG 耦合設計確實能在不損及精度的前提下有效節省 25% 參數與算力  
。因此，在資源受限、序列中等長度或邊緣低延遲部署情境下，GRU 以 75% 參數與算力提供更佳的訓練迭代效率  
；在需要多尺度獨立計數或精細記憶隔離的深層任務中，配備正遺忘偏置（或 Chrono 初始化）的 LSTM 則具備更高的表達自由度。

## **三、Seq2Seq 資訊瓶頸與 Attention 機制誕生**

### **3.1 固定維度 Context Vector 的資訊論瓶頸與長句崩潰實證**

在神經機器翻譯（NMT）與通用序列轉導任務中，Sutskever et al.（2014）與 Cho et al.（2014a）確立了經典的 RNN Encoder-Decoder（Seq2Seq）典範  
：Encoder 逐步讀取長度為 $S$ 的來源序列 \$x \= (x\_1, \\dots, x\_S)\$，並將末步隱狀態壓縮為單一固定維度語境向量 $c={h}_{S}\in {R}^{{d}_{h}}$；Decoder 則以此靜態向量 $c$ 為初始條件，自回歸地分解目標序列機率：  
\$\$\\log p(y \\mid x) \= \\sum\_{t=1}^{T} \\log p(y\_t \\mid y\_{\<t}, c)\$\$  
此架構在長序列下暴露了**表徵容量**與**梯度歸因**雙重瓶頸。從資訊論角度看，任意長度 $S$ 的句子所攜帶的資訊量隨 $S$ 線性增長，強行將變長來源壓縮至固定維度向量 $c\in {R}^{{d}_{h}}$ 必然在句長超過訓練分佈時發生資訊溢位，導致早期詞彙語義遭後期狀態覆寫  
。從梯度傳播視角看，來源首詞 ${x}_{1}$ 與目標首詞 ${y}_{1}$ 之間相隔整整 $S$ 個 Encoder 狀態轉移；即便使用 LSTM，長距離誤差歸因仍會嚴重稀釋  
。  
實證基準清楚驗證了此崩潰現象。Cho et al.（2014b）在法譯英基準上發現，基礎 RNN Encoder-Decoder（RNNencdec）在短句表現尚可，但 BLEU 分數隨句長增長而急劇惡化  
。Sutskever et al.（2014）提出**反轉來源句詞序**（輸入 \$x\_S, \\dots, x\_1\$ 而目標維持 \$y\_1, \\dots, y\_T\$），透過拉近句首對應詞的處理距離，在 WMT'14 英譯法上成功將單模型 4 層 LSTM 的測試困惑度由 5.8 降至 4.7、BLEU 由 26.17（文中摘要約 25.9）提升至 30.59（五模型集成達 34.81 BLEU，超越傳統統計機器翻譯基線 Moses 的 33.30）  
。然而反轉詞序僅是將遠距瓶頸推移至句尾，並未從根源解除單一固定向量承載全句資訊的限制。  
Bahdanau、Cho 與 Bengio（2015）提出的軟對齊注意力機制（RNNsearch）徹底改寫了這一格局：Encoder 保留所有來源位置的雙向隱狀態序列 \$\\{h\_1, \\dots, h\_S\\}\$，Decoder 在生成每個目標詞 ${y}_{t}$ 時動態計算專屬語境向量 ${c}_{t}=\sum\limits_{s=1}^{S}{\alpha }_{t,s}{h}_{s}$  
，等同在解碼第 $t$ 步與任意來源位置 $s$ 之間直接拉起長度為 $O(1)$ 的可微分梯度捷徑。在 WMT'14 英譯法全測試集上，訓練上限 50 詞的 RNNsearch-50 取得 26.75 BLEU，大幅領先固定向量基線 RNNencdec-50 的 17.82 BLEU（領先 8.93 BLEU）；僅以 30 詞內訓練的 RNNsearch-30（21.50 BLEU）甚至擊敗了在 50 詞訓練的 RNNencdec-50，且 RNNsearch-50 在長度達 50 詞以上的長句中幾乎未見性能衰退  
。須嚴謹註記，Bahdanau 的 RNNsearch 同步將單向編碼器改為雙向 GRU，原論文未對 Attention 單獨執行消融  
；而隨後 Luong et al.（2015）在統一單向堆疊 LSTM 骨幹下，將包含詞序反轉與 Dropout 的強無注意力基線（WMT'14 英譯德 14.0 BLEU）透過導入 Local-p General Attention 與 Input-Feeding 推升至 19.0 BLEU（加入未知詞替換後達 20.9，WMT'15 集成更達 25.9 BLEU SOTA；雖然該 5.0 BLEU 總增益屬於整體系統升級組合，而非單一組件隔離消融），進一步印證了動態對齊在長句轉導中的決定性價值  
。

### **3.2 Bahdanau Additive、Luong Multiplicative 與 Scaled Dot-Product Attention 嚴格對照**

三代 Attention 機制的演進不僅體現在對齊評分函數的數學形式，更深刻地重塑了**對齊計算時機**、**張量維度佈局**與**硬體矩陣乘法相容性**  
。以下統一令批次大小為 $B$，來源序列長度為 $S$，目標序列長度為 $T$，Encoder 輸出標註維度為 ${d}_{e}$（如 Bahdanau 雙向拼接後為 $2{d}_{enc}$），Decoder 隱狀態維度為 ${d}_{d}$，對齊隱層維度為 ${d}_{a}$。  
**Bahdanau Additive Attention（2015）** 採用前置對齊（Pre-step Alignment）策略——在計算當前步 Decoder 狀態 ${s}_{t}$ 之前，即以上一步狀態 ${s}_{t-1}\in {R}^{{d}_{d}}$ 作為查詢向量，透過單隱層前饋網路評估與所有來源標註 ${h}_{s}\in {R}^{{d}_{e}}$ 的相容性  
：

${e}_{t,s}={v}_{a}^{\top }\tanh \left({{W}_{a}{s}_{t-1}+{U}_{a}{h}_{s}}\right),{\alpha }_{t,s}=\frac{\exp ({e}_{t,s})}{\sum\limits_{s'=1}^{S}\exp ({e}_{t,s'})},{c}_{t}=\sum\limits_{s=1}^{S}{\alpha }_{t,s}{h}_{s}$  
其中可學習參數為 ${W}_{a}\in {R}^{{d}_{a}\times {d}_{d}}$、${U}_{a}\in {R}^{{d}_{a}\times {d}_{e}}$ 與 ${v}_{a}\in {R}^{{d}_{a}}$。取得動態語境 ${c}_{t}$ 後，才連同前步目標詞 ${y}_{t-1}$ 一起送入 Decoder 更新狀態 \$s\_t \= \\operatorname{RNN}\_{\\text{dec}}(s\_{t-1}, \[y\_{t-1}; c\_t\])\$，最後結合 $({s}_{t},{y}_{t-1},{c}_{t})$ 預測 ${y}_{t}$  
。實作上雖可於解碼前一次性預計算 ${U}_{a}{h}_{s}$（形狀 $[B,S,{d}_{a}]$），但每步仍須將 ${W}_{a}{s}_{t-1}$（$[B,1,{d}_{a}]$）廣播相加並施加逐元素 $\tanh$。若欲跨 $T$ 個查詢步全序列並行化，中間張量 ${W}_{a}S+{U}_{a}H$ 將膨脹為四維張量 $[B,T,S,{d}_{a}]$——在 $B=32,T=S=512,{d}_{a}=512$（FP32）配置下，僅此單一中間張量即耗用 **16,384 MB（16 GB）** 顯存，徹底阻斷高並行度擴展  
。  
**Luong Multiplicative Attention（2015）** 改採更模組化的後置對齊（Post-step Alignment）流程  
。Decoder 先行推進取得當前步頂層 LSTM 隱狀態 \$s\_t \= \\operatorname{RNN}\_{\\text{dec}}(s\_{t-1}, \[y\_{t-1}; \\tilde{s}\_{t-1}\])\$（透過 **Input-Feeding** 將上一步注意力融合狀態 ${\tilde{s}}_{t-1}$ 餵回本步輸入，使模型能追蹤歷史對齊覆蓋進度）  
。隨後以 ${s}_{t}$ 計算對齊分數，並提出三種評分形式  
：  
\$\$e\_{t,s} \= \\begin{cases} s\_t^\\top h\_s, & \\text{Dot} \\quad (d\_d \= d\_e) \\\\ s\_t^\\top W\_a h\_s, & \\text{General / Bilinear} \\quad (W\_a \\in \\mathbb{R}^{d\_d \\times d\_e}) \\\\ v\_a^\\top \\tanh\\\!\\big(W\_a \[s\_t; h\_s\]\\big), & \\text{Concat} \\quad (W\_a \\in \\mathbb{R}^{d\_a \\times (d\_d \+ d\_e)}) \\end{cases}\$\$  
計算加權語境 ${c}_{t}=\sum\limits_{s=1}^{S}{\alpha }_{t,s}{h}_{s}$ 後，經線性融合與 $\tanh$ 構成注意力隱狀態 ${\tilde{s}}_{t}=\tanh ({W}_{c}[{c}_{t};{s}_{t}])$，再輸入 Softmax 詞表投影 \$p(y\_t) \= \\operatorname{softmax}(W\_y \\tilde{s}\_t)\$  
。Luong et al. 並進一步區分 **Global Attention**（掃描全部 $S$ 個來源狀態）與 **Local Attention**（僅聚焦於對齊中心 ${p}_{t}$ 周圍寬度 $2D+1$ 的窗口 $[{p}_{t}-D,{p}_{t}+D]$，含單調對齊 Local-m 令 ${p}_{t}=t$ 與預測對齊 Local-p 令 ${p}_{t}=S\cdot \sigma ({v}_{p}^{\top }\tanh ({W}_{p}{s}_{t}))$ 並乘上高斯窗口權重 $\exp \left({-\frac{(s-{p}_{t}{)}^{2}}{2(D/2{)}^{2}}}\right)$，幾乎處處可微）  
。最關鍵的工程演進在於 Dot 與 General 形式將對齊評分化約為純雙線性矩陣乘法（GEMM），並行化後中間分數張量僅為三維 $[B,T,S]$——前述同樣配置僅佔 **32 MB**，較 Bahdanau 節省 512 倍顯存  
。  
**Scaled Dot-Product Attention（Vaswani et al., 2017）** 將查詢、鍵、值統一抽象為矩陣 $Q\in {R}^{T\times {d}_{k}}$、$K\in {R}^{S\times {d}_{k}}$、$V\in {R}^{S\times {d}_{v}}$，並導入關鍵縮放因子 $\frac{1}{\sqrt{{d}_{k}}}$  
：  
\$\$\\operatorname{Attention}(Q, K, V) \= \\operatorname{softmax}\\\!\\left(\\frac{Q K^\\top}{\\sqrt{d\_k}}\\right) V\$\$  
為何未縮放的點積注意力在大維度 ${d}_{k}$ 下會敗給 Bahdanau 加法注意力？Vaswani et al.（腳註 4）給出了精確的變異數解釋  
：假設向量 $q,k\in {R}^{{d}_{k}}$ 各分量為相互獨立、均值 0、變異數 1 的隨機變數，則內積 $z={q}^{\top }k=\sum\limits_{i=1}^{{d}_{k}}{q}_{i}{k}_{i}$ 滿足：  
\$\$\\mathbb{E}\[z\] \= \\sum\_{i=1}^{d\_k} \\mathbb{E}\[q\_i\]\\mathbb{E}\[k\_i\] \= 0, \\qquad \\operatorname{Var}(z) \= \\sum\_{i=1}^{d\_k} \\operatorname{Var}(q\_i k\_i) \= \\sum\_{i=1}^{d\_k} \\mathbb{E}\[q\_i^2\]\\mathbb{E}\[k\_i^2\] \= d\_k\$\$  
內積標準差隨 $\sqrt{{d}_{k}}$ 擴張。當 ${d}_{k}$ 較大時，點積數值落入極端尾部，將 Softmax 推向近似 one-hot 的飽和區，此時 Softmax 雅可比 $\frac{\partial {p}_{i}}{\partial {z}_{j}}={p}_{i}({\delta }_{ij}-{p}_{j})\rightarrow 0$，造成嚴重梯度消失  
。乘上 $\frac{1}{\sqrt{{d}_{k}}}$ 後，\$\\operatorname{Var}\\\!\\left(\\frac{q^\\top k}{\\sqrt{d\_k}}\\right) \= 1\$，使分數尺度與特徵維度解耦，在保留純 GEMM 硬體高效性的同時徹底修復大維度梯度衰減  
。

| 對照面向 | Bahdanau Additive (2015) | Luong Multiplicative (2015) | Scaled Dot-Product (2017) |
| :---- | :---- | :---- | :---- |
| 評分函數 ${e}_{t,s}$ | ${v}_{a}^{\top }\tanh ({W}_{a}{s}_{t-1}+{U}_{a}{h}_{s})$ | ${s}_{t}^{\top }{h}_{s}$（Dot）或 ${s}_{t}^{\top }{W}_{a}{h}_{s}$（General） | \$\\dfrac{q\_t^\\top k\_s}{\\sqrt{d\_k}}\$ |
| 對齊計算時機 | **Pre-step**：以 ${s}_{t-1}$ 算 ${c}_{t}$ 後再算 ${s}_{t}$ | **Post-step**：先算 ${s}_{t}$ 再算 ${c}_{t}$ 與 ${\tilde{s}}_{t}$ | **全序列同步並行**：無時間步遞迴依賴 |
| 解碼器計算流 | ${s}_{t-1}\rightarrow {\alpha }_{t}\rightarrow {c}_{t}\rightarrow {s}_{t}\rightarrow {y}_{t}$ | ${s}_{t-1}\rightarrow {s}_{t}\rightarrow {\alpha }_{t}\rightarrow {c}_{t}\rightarrow {\tilde{s}}_{t}\rightarrow {y}_{t}$ | \$X \\xrightarrow{W\_Q, W\_K, W\_V} (Q, K, V) \\to \\text{GEMM} \\to Y\$ |
| 對齊參數矩陣 | ${W}_{a}\in {R}^{{d}_{a}\times {d}_{d}},{U}_{a}\in {R}^{{d}_{a}\times {d}_{e}},{v}_{a}\in {R}^{{d}_{a}}$ | Dot：0；General：${W}_{a}\in {R}^{{d}_{d}\times {d}_{e}}$ | 獨立 ${W}_{Q},{W}_{K}\in {R}^{d\times {d}_{k}},{W}_{V}\in {R}^{d\times {d}_{v}}$ |
| 並行化中間分數張量 | $[B,T,S,{d}_{a}]$（四維顯存瓶頸） | $[B,T,S]$（三維矩陣相容） | $[B,H,T,S]$（純 GEMM 相容，利於多頭並行） |
| 大維度數值穩定性 | 經 $\tanh$ 限幅，較穩定 | 未縮放 Dot 在大 ${d}_{h}$ 下易致 Softmax 飽和 | $\frac{1}{\sqrt{{d}_{k}}}$ 維持單位變異數，穩定收斂 |
| 典型配合骨幹 | 單層 BiGRU \+ 單層 GRU | 多層堆疊單向 LSTM \+ Input-Feeding | Multi-Head Transformer \+ LayerNorm \+ Residual |

## **四、從循環序列到現代 LLM 引擎的架構橋接**

### **4.1 複雜度、硬體並行度與 GPU Roofline 算術強度剖析**

現代大型語言模型（LLM）全面捨棄 RNN 並轉向 Transformer Self-Attention，核心驅動力來自**算法拓撲與現代 GPU 硬體微架構的深度匹配**。Vaswani et al.（2017）Table 1 從三個正交維度對序列建模層進行了系統量化對比（令序列長度為 $T$、表徵維度為 $d$、卷積核寬度為 $k$、局部注意力窗口為 $r$）  
：

| 網路層類型（Layer Type） | 單層計算複雜度 | 最小串行步數（Sequential Ops） | 任意兩點最大路徑長度（Max Path Length） |
| :---- | :---- | :---- | :---- |
| **Self-Attention** | $O({T}^{2}\cdot d)$ | $O(1)$ | $O(1)$ |
| **Recurrent（RNN/LSTM/GRU）** | $O(T\cdot {d}^{2})$ | $O(T)$ | $O(T)$ |
| **Convolutional** | $O(k\cdot T\cdot {d}^{2})$ | $O(1)$ | $O({\log }_{k}T)$ |
| **Self-Attention（Restricted）** | $O(r\cdot T\cdot d)$ | $O(1)$ | $O(T/r)$ |

表中蘊含兩項決定性的系統工程優勢。第一是**有效記憶路徑長度歸一**：學習長程依賴的難易度高度取決於前向與反向訊號須穿越的路徑長度  
。循環層無論門控多複雜，資訊由位置 1 傳遞至位置 $T$ 仍須經歷 $O(T)$ 次連續狀態覆寫；Self-Attention 則將任意兩 Token 間的通訊距離壓縮為常數 $O(1)$  
。此外，只要序列長度小於模型寬度（$T<d$，此條件在傳統翻譯與早期預訓練階段常成立），Self-Attention 的理論複雜度 $O({T}^{2}d)$ 甚至低於循環層的 $O(T{d}^{2})$  
。  
第二則是 **GPU Roofline 模型下的算術強度（Arithmetic Intensity）鴻溝**。現代 GPU 的峰值矩陣算力增速遠高於顯存頻寬。以本報告實驗目標 NVIDIA T4（Turing 架構，16 GB GDDR6）為例，其 FP32 算力為 8.1 TFLOPS、FP16 Tensor Core 算力為 65 TFLOPS；依 320 GB/s 標稱頻寬核算（註：NVIDIA 原始規格表亦標示 300 GB/s）  
，其 Roofline 轉折點（Ridge Point）在 FP32 為 **25.3 FLOP/Byte**，在 FP16 Tensor Core 飆升至 **203.1 FLOP/Byte**  
；而資料中心主力 NVIDIA H100 SXM（989 TFLOPS 稠密 BF16，3,350 GB/s HBM3）的轉折點更高達 **295.2 FLOP/Byte**  
。  
在此硬體約束下，RNN 的 $O(T)$ 串行依賴造成致命的算力閒置：由於 ${h}_{t}$ 嚴格依賴 ${h}_{t-1}$，系統無法將序列維度 $T$ 折疊（Fold）進矩陣乘法的批次維度。每步循環投影僅為 $[B,d]\times [d,d]$ 矩陣乘積，在 FP16 下其算術強度僅與 $B$ 同階（單請求 $B=1$ 時僅約 1 FLOP/Byte，遠低於 200–300 FLOP/Byte 轉折點），導致 GPU 在長序列受顯存限制而無法拉大 $B$ 時深陷**記憶體頻寬瓶頸（Memory-Bandwidth Bound）**，並疊加 $T$ 次核心啟動與同步延遲  
。反之，Transformer 在訓練與推論 Prefill 階段可將所有 $B\times T$ 個 Token 打包為單次大型 GEMM（$[BT,d]\times [d,d]$），輕易越過 Roofline 轉折點並飽和 Tensor Core 算力  
；結合 Ba et al.（2016）提出、僅依賴單步特徵統計而不受變長批次制約的 Layer Normalization 穩定殘差流  
，Transformer 得以順利跨入百億至千億參數預訓練時代。

### **4.2 推論階段的翻轉：KV Cache 記憶體牆與狀態壓縮視角**

當模型進入自回歸解碼（Decode，每次僅生成 1 個 Token）階段，Transformer 與 RNN 的效率對比發生劇烈翻轉。為避免每步重算全序列 $O({T}^{2})$ 注意力，現代 LLM 推論引擎必須在顯存中快取所有歷史層的 Key 與 Value 張量（**KV Cache**），每筆請求的顯存佔用為  
：

$Memor{y}_{KV}=2\cdot L\cdot {n}_{kv}\cdot {d}_{head}\cdot T\cdot {b}_{bytes}$  
其中 $L$ 為層數，${n}_{kv}$ 為 KV 注意力頭數（Multi-Head Attention 為 ${n}_{q}$，Grouped-Query Attention 如 GQA-8 則為 8），${b}_{bytes}$ 為精度位元組數（FP16/BF16 為 2 Bytes）  
。以 8B 級別模型（$L=32,{d}_{model}=4096,{d}_{head}=128$, FP16）為例，單一請求的 KV Cache 隨上下文長度呈線性膨脹  
：在 $T=4K$ 時，MHA 佔 **2.00 GB**、GQA-8 佔 **0.50 GB**；至 $T=32K$ 時，MHA 已膨脹至 **16.00 GB**（單筆請求即填滿整張 T4）、GQA-8 佔 **4.00 GB**；推升至 $T=128K$ 時，MHA 高達 **64.00 GB**，即便採 GQA-8 單筆請求仍須耗費 **16.00 GB**  
。每生成一個新 Token，GPU 都必須將這份 $O(T)$ 規模的 KV Cache 從 HBM 完整掃描至片上 SRAM，造成長文本推論同時面臨顯存容量牆與 $O(T)$ 頻寬延遲瓶頸  
。  
若從狀態壓縮（State Compression）的統一理論光譜審視，三類序列架構實質上對應了「狀態容量」與「檢索保真度」的三個典型錨點。傳統 RNN 與 LSTM 將整段歷史壓縮進 $O(d)$ 的固定向量，享有極致常數記憶體卻伴隨嚴重資訊損耗；Transformer Self-Attention 拒絕任何歷史壓縮，以 $O(T\cdot d)$ 動態增長的 KV Cache 充當無損隨機存取記憶體，換取精確任意位置查詢卻撞上記憶體牆  
；而 Linear Attention 與選擇性 SSM（Mamba）則選擇固定大小的二維矩陣狀態（每層每頭 $O({d}_{k}\cdot {d}_{v})$ 或 $O({d}_{inner}\cdot N)$），在將記憶容量較向量 RNN 擴張數十至上百倍的同時，嚴格鎖定 $O(1)$ 推論狀態體積。以同等 8B 級別推算，Mamba-1（64 層, ${d}_{inner}=8192,N=16$, FP32）單請求常數狀態僅 **32.0 MB**，Mamba-2（64 層, $N=128$, FP16）僅 **128.0 MB**，Linear Attention（32 層, 32 頭, ${d}_{k}={d}_{v}=128$, FP16）亦僅 **32.0 MB**——在 128K 上下文下較 GQA-8 KV Cache 縮減 **128 至 512 倍**，較 MHA 縮減 **512 至 2,048 倍**  
。

### **4.3 Linear Attention、Mamba / Mamba-2（SSD）與 Hybrid 引擎的範式融合與邊界**

為重新結合「Transformer 級並行訓練」與「RNN 級常數推論記憶體」，近年研究沿著核化線性注意力與選擇性狀態空間模型兩條脈絡前進，最終在結構化矩陣理論下實現數學統一。  
在線性注意力方面，Katharopoulos et al.（2020）於《Transformers are RNNs》將 Softmax 相似度替換為非負特徵映射內積 \$\\operatorname{sim}(q, k) \= \\phi(q)^\\top \\phi(k)\$（如 \$\\phi(x) \= \\operatorname{elu}(x) \+ 1\$）  
。在因果遮罩下，憑藉矩陣乘法結合律，自回歸計算化約為精確的線性遞迴，僅須維護兩個固定大小狀態——記憶矩陣 ${S}_{t}\in {R}^{{d}_{k}\times {d}_{v}}$ 與歸一化向量 ${z}_{t}\in {R}^{{d}_{k}}$  
：

${S}_{t}={S}_{t-1}+\phi ({k}_{t}){v}_{t}^{\top },{z}_{t}={z}_{t-1}+\phi ({k}_{t}),{y}_{t}=\frac{\phi ({q}_{t}{)}^{\top }{S}_{t}}{\phi ({q}_{t}{)}^{\top }{z}_{t}}$  
此雙重形態使推論 Decode 階段得以每步 $O({d}^{2})$ 算力與 $O(1)$ 記憶體執行（在極長序列自回歸生成上較標準 Transformer 加速高達 4,000 倍）  
；訓練與 Prefill 階段則可切換為**分塊並行模式（Chunk-Parallel Mode）**——將序列切為大小 $C$ 的區塊，塊內以 Tensor Core 矩陣乘法並行處理，塊間傳遞壓縮狀態 $S$，達成 $O(TC{d}^{2})$ 全 GPU 並行  
。  
在狀態空間模型方面，早期結構化 SSM（如 S4）源於連續時間線性時不變系統（LTI）$h'(t)=Ah(t)+Bx(t),y(t)=Ch(t)$，經零階保持（Zero-Order Hold, ZOH）離散化為  
：  
\$\$\\bar{A} \= \\exp(\\Delta A), \\qquad \\bar{B} \= (\\Delta A)^{-1}\\big(\\exp(\\Delta A) \- I\\big) \\cdot \\Delta B \\approx \\Delta B, \\qquad h\_t \= \\bar{A} h\_{t-1} \+ \\bar{B} x\_t, \\qquad y\_t \= C h\_t\$\$  
LTI 系統雖可於訓練期轉為全局卷積，卻因參數不隨輸入改變而缺乏針對離散符號進行內容過濾的能力  
。**Mamba（Gu & Dao, 2023）** 導入輸入相依的選擇性機制：${\Delta }_{t},{B}_{t},{C}_{t}=f({x}_{t})$  
。從動力學觀點看，${\Delta }_{t}$ 泛化了 RNN 的門控開關——${\Delta }_{t}$ 增大時（配合負實部對角 $A$）使 ${\bar{A}}_{t}\rightarrow 0$ 而重置舊記憶並寫入當前輸入；${\Delta }_{t}\rightarrow 0$ 時使 ${\bar{A}}_{t}\rightarrow I$ 而忽略雜訊輸入、無限期保留既有狀態  
。為克服時變遞迴失去卷積並行性的挑戰，Mamba 設計了**硬體感知平行掃描（Hardware-Aware Parallel Scan）**：透過核心融合將離散化與掃描全程鎖在 GPU 高速片上 SRAM 內執行，不將膨脹的 $(B,T,D,N)$ 狀態實體化回慢速 HBM，反向傳播時再以重計算取代快取，實現線性時間高吞吐訓練  
。其後的 **Mamba-2（Dao & Gu, 2024）** 更提出**結構化狀態空間對偶（SSD）**，證明當狀態轉移矩陣簡化為純量乘單位陣（${\bar{A}}_{t}={a}_{t}I$）時，選擇性 SSM 等價於一個 $N$\-半可分矩陣（$N$\-Semiseparable Matrix）${M}_{ij}={C}_{i}^{\top }\left({\prod\limits_{k=j+1}^{i}{a}_{k}}\right){B}_{j}$，與帶衰減遮罩的因果線性注意力完全同構  
。藉此對偶，Mamba-2 將主要運算重構為對 Tensor Core 最友善的**分塊矩陣乘法（Chunkwise GEMM）**，在擴張狀態維度 $N$ 的同時將核心速度較 Mamba-1 提升 2 至 8 倍  
。  
然而，固定大小狀態的理論瓶頸並未被演算法工程完全消除。Jelassi et al.（ICML 2024）以資訊論嚴格證明：一個僅兩層的 Transformer 可藉由 $n$\-gram 雜湊檢索複製長度隨注意力頭數呈**指數增長**的隨機字串；相對地，任何具固定狀態空間 $S$ 的廣義狀態空間模型（GSSM），只要狀態位元容量滿足 \$\\operatorname{mem}(\\mathcal{S}) \< L \\log(\|D\|) \- 1\$，在均勻隨機字串複製上的錯誤率必超過 50%  
。實證顯示，在 300-Token 隨機複製任務中，Transformer 所需的訓練樣本量較最佳 GSSM 少 **100 倍**；在預訓練模型的上下文電話簿檢索中，當條目達 70 筆以上時，僅 410M 參數的 Pythia Transformer 即可擊敗近 7 倍大的 2.8B Mamba 模型  
。Arora et al.（2024）在多查詢關聯回憶（MQAR）基準上亦觀察到一致現象：純線性注意力缺乏精準的局部移位比對與查表能力  
。  
正因如此，超長上下文 LLM 引擎的實務前沿已收斂至**混合架構（Hybrid Transformer-SSM / Linear Attention）**。最具代表性的生產級實踐為 AI21 的 **Jamba / Jamba-1.5**（Lieber et al., 2024）  
：以 **1:7 的比例**交錯堆疊 GQA Attention 層與 Mamba 層（Jamba 52B／12B 活躍參數共 32 層中僅保留 4 層 Attention；Jamba-1.5-Large 398B／94B 共 72 層亦採 1:7 比例，並搭配 MoE 與 Mamba 層內 RMSNorm 防止大規模訓練發散）  
。僅需保留八分之一的 Attention 層，便徹底修補了純 Mamba 在 Few-shot 格式遵循與上下文複製上的性能斷崖（例如 IMDB 任務由純 Mamba 的 48.8 躍升至 Hybrid 的 90.9，超越純 Attention 的 84.1）  
，同時將 256K 上下文的 16-bit KV Cache 壓縮至僅 4 GB（Jamba-1.5-Mini）與 9 GB（Jamba-1.5-Large），遠低於 Mixtral 8x7B／Llama-3.1-8B 的 32 GB 與 Llama-3.1-405B 的 252 GB，且 Jamba-1.5-Large 在 RULER 256K 長文本檢索評測中仍維持 93.9% 的高精確率  
。這一架構合流標誌著序列建模的螺旋上升回歸：少數 Softmax Attention 層負責無損隨機檢索，而多數線性狀態空間層承擔高效流式壓縮。

## **五、Colab 單卡 T4 輕量對照實驗規格（Lab 03）**

為使研究員與系統工程師能在低成本單卡環境下親手驗證前述梯度衰減定理與 Attention 資訊瓶頸，本節設計一套兩階段對照實驗 **Lab 03**，精準鎖定 Google Colab 標準配備之單張 **NVIDIA Tesla T4（16 GB GDDR6, 300–320 GB/s, FP32 8.1 TFLOPS / FP16 65 TFLOPS, 70 W TDP）**  
，確保全套訓練、梯度探測、OOD 外推評估與圖表繪製皆可於 **8–10 分鐘**內穩定收斂。

### **5.1 硬體預算估算與兩階段配置總覽**

在 ${d}_{h}\in \{128,256\}$ 的輕量循環模型規模下，T4 執行時間主要受限於 CUDA 核心啟動與小張量同步延遲，而非 Tensor Core 峰值算力，因此**全程採 FP32 精度**。這不僅省去 AMP GradScaler 在短小迴圈中的額外開銷，更確保梯度範數探測能精準解析至 $1{0}^{-38}$ 量級而不提早下溢為 FP16 零值。以下耗時為基於 T4 硬體規格與 PyTorch cuDNN 單步開銷所做的**保守上限分析估算**（假設 Phase A 於 $T=20,50,100,200$ 的保守單步耗時分別為 1.5、2.2、3.5、6.0 ms；Phase B 含 Python 注意力解碼迴圈之保守單步耗時為 25 ms）  
：核心必跑組（Phase A 的 12 組訓練共約 47.5 秒即 **0.79 分鐘**，加上 Phase B 的 3 組核心模型與繪圖共約 120 秒即 **2.00 分鐘**）合計僅需 **2.79 分鐘**，在 8–10 分鐘預算內保留逾 5–7 分鐘的充足餘裕以容納遺忘門消融、Copy-Memory 延伸與縮放點積對照  
。

| 實驗階段 | 任務與對照組設計 | 模型寬度與 PyTorch 參數量 | 訓練步數與批次 | 保守估算耗時（上限） | 估算峰值 VRAM |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **Phase A（核心 12 組）** | Adding Problem 掃描 $T\in \{20,50,100,200\}$ \+ $T=200$ 梯度範數探測 | 1 層 RNN（16,896）、GRU（50,688）、LSTM（67,584），${d}_{x}=2,{d}_{h}=128$ | $B=128$，每組 1,200 步 | **0.79 分鐘**（約 48 秒） | \< 1.5 GB（激活 \~125 MB） |
| **Phase A（消融／延伸）** | $T=200$ LSTM 遺忘門偏置消融（${b}_{f}=0$ vs. 1 vs. Chrono）+ 選修 Copy-Memory | 同上（Copy-Memory 輸出維度 $V=10$） | 每組 1,000–1,200 步 | \~1.5–2.0 分鐘 | \< 1.5 GB |
| **Phase B（核心 3 組）** | 變長序列反轉（訓練 $L\in [10,30]$，測試 $L\in \{10,20,30,40,50,60\}$） | No-Attn GRU / Bahdanau Additive / Luong General（單層 ${d}_{e}=128,{d}_{h}=256$；GRU 296,448 參） | $B=128$，每組 1,200 步 | **2.00 分鐘**（含評估與熱力圖） | \< 1.8 GB（激活 \~113 MB） |
| **Phase B（縮放消融）** | Luong Unscaled Dot vs. Scaled Dot（$/\sqrt{256}=/16$）對照 | 同 Phase B 骨幹 | 每組 1,200 步 | \~0.8 分鐘 | \< 1.8 GB |
| **全套合計** | 核心組（2.79 分鐘）+ 全部選修消融與繪圖 | — | — | **\~5.1–5.6 分鐘**（遠低於 8–10 分鐘上限） | **\< 2.0 GB / 16 GB** |

### **5.2 階段 A：合成長距離記憶與梯度範數衰減驗證**

主實驗選用標準 **Adding Problem**（Hochreiter & Schmidhuber, 1997; Arjovsky et al., 2016）  
。每筆輸入為張量 $X\in {R}^{T\times 2}$，第一通道 ${u}_{t}\sim U(0,1)$ 獨立同分佈採樣；第二通道為二值標記遮罩 ${m}_{t}\in \{0,1\}$，在前半區間 \$\[0, \\lfloor T/2 \\rfloor)\$ 與後半區間 \$\[\\lfloor T/2 \\rfloor, T)\$ 各隨機選取恰好一個位置置為 1（其餘為 0），確保跨半序列長程依賴。迴歸目標為 $y={u}_{{t}_{1}}+{u}_{{t}_{2}}\in [0,2]$，以 MSE 為損失函數。該任務具備明確的**解析無記憶基線**：常數預測器 $\hat{y}=E[y]=1.0$ 的精確期望均方誤差為 \$\\operatorname{Var}(u\_{t\_1}) \+ \\operatorname{Var}(u\_{t\_2}) \= \\frac{1}{12} \+ \\frac{1}{12} \= \\frac{1}{6} \\approx 0.1667\$  
。若在餘裕時間內加跑 **Copy-Memory Task**（依 Arjovsky et al. 定義總長 $T+20$：前 10 位為 \$\\{1 \\dots 8\\}\$ 隨機符號、接續 $T$ 位空白 0、1 位觸發符 9 與 9 位空白，目標為前 $T+10$ 步輸出 0 後於末 10 步精準復現前 10 位符號），其無記憶基線之全序列交叉熵精確值為 $\frac{10\ln 8}{T+20}$（於 $T=20,50,100,200$ 分別為 0.5199、0.2971、0.1733 與 0.0945 nats；末 10 步局部交叉熵恆為 $\ln 8\approx 2.0794$ nats），可用作即時診斷模型是否陷入停滯的數值門檻  
。  
模型與優化配置方面，受測主體為單層 Vanilla RNN (tanh)、GRU 與 LSTM（${d}_{h}=128$，末步隱狀態接 nn.Linear(128, 1\)）。於 $T=200$ 額外增設三組遺忘門偏置消融：LSTM (b\_f \= 0\)、LSTM (b\_f \= 1.0) 與 LSTM (Chrono Init: b\_f \~ log U\[1, T-1\], b\_i \= \-b\_f)  
，直接驗證本報告 2.1 節推導的遺忘門衰減邊界條件；並於 $T=100$ 對 Vanilla RNN 補跑一組 200 步的「關閉 Gradient Clipping」探測，以捕捉高曲率懸崖導致的梯度爆炸尖峰。訓練全程採線上即時合成資料流（Batch Size \= 128，訓練 1,200 步，共 153,600 筆獨立樣本），優化器採 Adam(lr=1e-3) 並統一開啟全域範數截斷 clip\_grad\_norm\_(params, max\_norm=1.0)，於固定 2,048 筆驗證集上每 100 步記錄 Test MSE。  
由於 PyTorch 的 nn.RNN、nn.GRU、nn.LSTM 底層呼叫融合的 cuDNN C++ Kernel，無法對中間時間步隱狀態直接掛載 .retain\_grad()，**隨時間步梯度範數衰減曲線**須依下列標準探測步驟執行：

1. 建立對應的單步單元 nn.RNNCell、nn.GRUCell 與 nn.LSTMCell，將受測模型訓練前／後的權重張量精確複製載入。  
2. 輸入同一批固定驗證資料（$B=64,T=200$），於 Python 迴圈中逐時間步推演，並在每步呼叫 h\_t.retain\_grad()（對 LSTM 同步呼叫 c\_t.retain\_grad()）。  
3. 僅對末步損失 ${L}_{T}$ 執行一次 loss\_T.backward()。  
4. 計算並彙整每個時間步 \$t \\in \\{1, \\dots, 200\\}\$ 的批次平均梯度範數 \$g\_h(t) \= \\mathbb{E}\_B\\\!\\left\[\\left\\\|\\frac{\\partial \\mathcal{L}\_T}{\\partial h\_t}\\right\\\|\_2\\right\]\$（以及 LSTM 細胞通道 \$g\_c(t) \= \\mathbb{E}\_B\\\!\\left\[\\left\\\|\\frac{\\partial \\mathcal{L}\_T}{\\partial c\_t}\\right\\\|\_2\\right\]\$），繪製半對數曲線 ${\log }_{10}g(t)$ 對回傳步數 $\Delta t=T-t$。

綜合既有理論與公開文獻趨勢，本階段的預期驗證判讀基準如下  
：在測試誤差方面，Vanilla RNN 預期於 $T=20$ 可順利收斂至低誤差，至 $T=50$ 出現顯著震盪，於 $T\in \{100,200\}$ 則鎖死於無記憶基線 0.1667 附近；相對地，GRU 與配備正遺忘偏置或 Chrono 初始化的 LSTM 預期在 $T=100$ 與 $T=200$ 皆能明確擊穿基線（其中 Chrono 初始化在 $T=200$ 預期較預設 ${b}_{f}=0$ 顯著加速收斂）  
。在梯度範數衰減曲線上，Vanilla RNN 的 ${\log }_{10}{g}_{h}(t)$ 應呈現清晰負斜率直線（指數級急墜，於數十步內跌破 $1{0}^{-6}$）；反觀 LSTM 的細胞通道 ${\log }_{10}{g}_{c}(t)$ 預期在 200 步跨度上保持近乎水平的高穿透帶，GRU 則展現極緩慢衰減的平緩斜率，直觀對照出乘法覆寫與門控加法通道的根本分野。

### **5.3 階段 B：Seq2Seq 資訊瓶頸與 Attention 對齊熱力圖驗證**

為免除外部語料下載與分詞雜訊、同時確保對齊關係具備 100% 可解析的幾何真值，本階段設計**變長合成序列反轉與長度外推任務（Variable-Length Sequence Reversal with OOD Length Generalization）**。詞表設為 $V=32$（28 個均勻採樣符號 ID 4..31 加 4 個特殊符號 \<PAD\>=0, \<BOS\>=1, \<EOS\>=2, \<UNK\>=3）。給定輸入 \$x \= (x\_1, \\dots, x\_L)\$，目標為嚴格反轉序列 \$y \= (x\_L, \\dots, x\_1, \\text{\<EOS\>})\$。訓練期間每批次均勻採樣長度 ${L}_{train}\in [10,30]$（動態補齊並產生有效遮罩）；評估階段則掃描包含分佈內與分佈外（OOD）的 6 個長度點 ${L}_{eval}\in \{10,20,30,40,50,60\}$（每長度 512 筆樣本），同步統計 **Token-level Accuracy** 與更嚴格的 **Sequence Exact-Match Accuracy**。此任務的診斷價值在於：每個解碼步 $t$ 存在唯一精確的來源真值位置 $s=L-t+1$，可毫無歧義地檢驗對齊熱力圖品質；同時當 $L>30$ 超出訓練分佈時，固定向量瓶頸會因資訊溢位而立刻現形。  
為嚴格控制變因，三組核心架構統一採用 ${d}_{e}=128$ 詞嵌入與總寬度 256 維的 GRU 編碼表徵。**Control 1（無 Attention Seq2Seq）** 使用單層單向 GRU Encoder（${d}_{h}=256$），僅以末步有效隱藏狀態 ${h}_{L}\in {R}^{256}$ 初始化單層 GRU Decoder（${d}_{h}=256$），解碼過程完全隔離歷史狀態。**Control 2（Bahdanau Additive Attention）** 採用單層雙向 GRU Encoder（每向 128 維拼接為 ${h}_{s}\in {R}^{256}$），以 \$\\tanh(W\_{\\text{init}} \\overleftarrow{h}\_1)\$ 初始化 Decoder；實作 **Pre-step Additive Attention**（${d}_{a}=128$），預計算 ${U}_{a}H\in {R}^{B\times S\times 128}$，每步計算 ${e}_{t,s}={v}_{a}^{\top }\tanh ({W}_{a}{s}_{t-1}+{U}_{a}{h}_{s})$，經 Padding Mask 與 Softmax 得 ${c}_{t}$ 後將 $[e({y}_{t-1});{c}_{t}]$ 送入 Decoder GRU。**Control 3（Luong Multiplicative Attention）** 共享與 Control 2 相同的 256 維雙向 Encoder 標註以精準隔離注意力形式差異，實作 **Post-step General Attention**（${e}_{t,s}={s}_{t}^{\top }{W}_{a}{h}_{s}$，${W}_{a}\in {R}^{256\times 256}$）搭配 **Input-Feeding**（將前步 ${\tilde{s}}_{t-1}=\tanh ({W}_{c}[{c}_{t-1};{s}_{t-1}])$ 與 $e({y}_{t-1})$ 拼接送入本步 GRU）  
；另加跑一組 **Luong Unscaled Dot vs. Scaled Dot（$/\sqrt{256}=/16$）** 消融，量化驗證大維度點積縮放對訓練初期梯度穩定性與注意力熵的影響  
。  
所有模型均以 Batch Size \= 128 訓練 1,200 步，採 Adam(lr=1e-3) 配 CosineAnnealingLR、梯度截斷 $\tau =1.0$、Teacher Forcing 比例 0.5 與 CrossEntropyLoss(ignore\_index=0)；測試階段一律採純自回歸貪婪解碼（Teacher Forcing \= 0.0）。實驗須產出三組核心診斷結果：第一為**長句準確率衰減曲線**（預期 No-Attn 在 $L\geq 30$ 發生 Exact-Match 斷崖崩潰，而 Bahdanau 與 Luong 在 $L\leq 30$ 維持近飽和精度並在 $L=40$–$50$ OOD 外推上大幅領先）；第二為 **$L\times L$ Attention 對齊熱力圖**（分別抽取 $L=20$ 與 $L=45$ 樣本，檢驗是否形成自右上 $(s=L,t=1)$ 至左下 $(s=1,t=L)$ 的銳利反對角線亮帶，並輔以平均注意力熵 $H(\alpha )=-\frac{1}{T}\sum\limits_{t,s}^{}{\alpha }_{t,s}\log ({\alpha }_{t,s}+\epsilon )$ 量化聚焦度）；第三為透過 torch.cuda.synchronize() 與 torch.cuda.max\_memory\_allocated() 實測的單步吞吐與峰值顯存對比，以驗證 Luong Batched MatMul（torch.bmm）較 Bahdanau 廣播加法更具硬體執行優勢。  
執行 Colab T4 實驗時，建議依循下列工程防呆檢查清單以確保對照嚴謹性：

1. **安全 Padding Mask 填值**：於 Softmax 前對 Encoder 補齊位置呼叫 masked\_fill(mask \== 0, \-1e9)，切忌使用 \-inf 以避免極端全遮蔽邊界觸發 NaN 梯度，同時防止長句外推時誤分配注意力給 \<PAD\>。  
2. **迴圈外預計算鍵值投影**：在 Bahdanau Attention 中務必將 ${U}_{a}H$ 提至解碼時間迴圈之外一次性計算，避免每步重複投影來源序列造成 3–5 倍無謂延遲。  
3. **跨架構同源隨機種子**：於各組訓練與梯度探測前統一鎖定 torch.manual\_seed(42) 與 torch.cuda.manual\_seed\_all(42)，確保三組模型與消融組於完全相同的驗證批次上執行配對比較。

## **六、關鍵參考論文清單**

下表按時間序彙整本報告理論推導、架構演進與系統實證所依循的關鍵里程碑文獻，包含年份、作者團隊、發表場域與核心貢獻摘要。

| 年份 | 作者與論文標題 | 發表場域 | 核心貢獻摘要 |
| :---- | :---- | :---- | :---- |
| **1990** | **J. L. Elman**, *Finding Structure in Time* | Cognitive Science | 提出經典 Simple Recurrent Network（Elman RNN），以時間延遲隱藏狀態循環連接建模離散序列中的潛在時間結構。 |
| **1990** | **R. J. Williams & J. Peng**, *An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories* | Neural Computation | 提出截斷隨時間反向傳播 $TBPTT({k}_{1},{k}_{2})$，將反向回溯深度與記憶體解耦於總序列長度，奠定長序列 RNN 線上訓練基礎。 |
| **1994** | **Y. Bengio, P. Simard & P. Frasconi**, *Learning Long-Term Dependencies with Gradient Descent is Difficult* | IEEE Trans. Neural Networks | 首次從數學與動力系統吸引子視角分析梯度消失病理，揭示穩健資訊鎖存（吸引域收縮）與有效梯度回傳間的根本矛盾。 |
| **1997** | **S. Hochreiter & J. Schmidhuber**, *Long Short-Term Memory* | Neural Computation | 提出 LSTM 與常數誤差流（Constant Error Carousel, CEC），以細胞狀態加法自連接搭配輸入／輸出門克服乘法梯度衰減，跨越逾千步長程依賴。 |
| **2000** | **F. A. Gers, J. Schmidhuber & F. Cummins**, *Learning to Forget: Continual Prediction with LSTM* | Neural Computation | 指出原始 LSTM 在連續序列中會因細胞狀態無界增長而飽和，引入自適應 Forget Gate 並提出正遺忘門偏置初始化原則。 |
| **2013** | **R. Pascanu, T. Mikolov & Y. Bengio**, *On the Difficulty of Training Recurrent Neural Networks* | ICML | 以最大奇異值 ${\sigma }_{\max\limits_{}}({W}_{hh})$ 與激活導數上界 $\gamma$ 建立梯度消失充分條件與爆炸必要條件，從高曲率懸崖幾何提出 Gradient Norm Clipping。 |
| **2014** | **K. Cho et al.**, *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation* & *On the Properties of Neural Machine Translation* | EMNLP / SSST | 提出 RNN Encoder-Decoder 架構與 GRU 單元，並首度實證揭露固定維度語境向量在長句翻譯下的 BLEU 急劇衰退瓶頸。 |
| **2014** | **I. Sutskever, O. Vinyals & Q. V. Le**, *Sequence to Sequence Learning with Neural Networks* | NeurIPS | 以多層 LSTM 實現端到端 Seq2Seq 翻譯（WMT'14 英譯法集成 34.81 BLEU），發現反轉來源句詞序可縮短首部依賴路徑並顯著提升優化效果。 |
| **2014** | **J. Chung, C. Gulcehre, K. Cho & Y. Bengio**, *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling* | NeurIPS Workshop | 系統性對比 Vanilla RNN、LSTM 與 GRU，證實兩種門控架構皆顯著優於傳統 $\tanh$ RNN，且參數精簡的 GRU 表現與 LSTM 相當。 |
| **2015** | **D. Bahdanau, K. Cho & Y. Bengio**, *Neural Machine Translation by Jointly Learning to Align and Translate* | ICLR | 提出 Additive Attention（RNNsearch），以雙向編碼與動態軟對齊打破固定向量瓶頸，使模型在 50 詞以上長句維持穩健翻譯品質。 |
| **2015** | **M.-T. Luong, H. Pham & C. D. Manning**, *Effective Approaches to Attention-based Neural Machine Translation* | EMNLP | 系統分類 Global 與 Local（Local-m / Local-p）注意力，提出基於當前步 ${s}_{t}$ 的 Multiplicative（Dot/General）評分與 Input-Feeding 機制。 |
| **2015** | **R. Jozefowicz, W. Zaremba & I. Sutskever**, *An Empirical Exploration of Recurrent Network Architectures* | ICML | 透過系統架構搜尋對比多種循環變體，證實僅將 LSTM 遺忘門偏置初始化為 1 即可抹平 LSTM 與 GRU 之間的性能差距。 |
| **2016** | **M. Arjovsky, A. Shah & Y. Bengio**, *Unitary Evolution Recurrent Neural Networks* | ICML | 透過複數么正矩陣約束循環權重奇異值恆為 1 以杜絕梯度爆炸，並確立 Adding Problem 與 Copy-Memory Task 的標準基準與基線分析。 |
| **2016** | **J. L. Ba, J. R. Kiros & G. E. Hinton**, *Layer Normalization* | arXiv | 提出跨隱藏層單樣本特徵維度的歸一化方法，克服 BatchNorm 不適用於變長 RNN 的缺陷並穩定深層序列網路的隱藏狀態動力學。 |
| **2017** | **K. Greff, R. K. Srivastava, J. Koutník, B. R. Steunebrink & J. Schmidhuber**, *LSTM: A Search Space Odyssey* | IEEE TNNLS | 透過 5,400 次超參數搜尋對 8 種 LSTM 變體執行消融，確認 Forget Gate 與輸出激活最為關鍵，且 CIFG 耦合可降參不損精度。 |
| **2017** | **C. Tallec & Y. Ollivier**, *Unbiasing Truncated Backpropagation Through Time* | arXiv | 嚴格指出固定長度 TBPTT 的梯度偏誤缺陷，並提出基於隨機截斷與逆機率補償的無偏演算法 ARTBP，揭示記憶體與梯度變異數的取捨。 |
| **2017** | **A. Vaswani et al.**, *Attention Is All You Need* | NeurIPS | 提出完全捨棄循環與卷積的 Transformer，以 Scaled Dot-Product（$\frac{1}{\sqrt{{d}_{k}}}$ 變異數歸一化）與 Multi-Head Self-Attention 實現 $O(1)$ 串行步數與路徑長度。 |
| **2018** | **C. Tallec & Y. Ollivier**, *Can Recurrent Neural Networks Warp Time?* | ICLR | 從時間形變不變性推導出門控機制的數學必然性，並提出 Chrono Initialization（\$b\_f \\sim \\log\\mathcal{U}\[1, T\_{\\max}-1\], b\_i \= \-b\_f\$）大幅強化超長程記憶。 |
| **2020** | **A. Katharopoulos, A. Vyas, N. Pappas & F. Fleuret**, *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention* | ICML | 透過核特徵映射與矩陣結合律將因果注意力改寫為 $O(1)$ 狀態的線性 RNN，首次建立 Transformer 與線性循環網路的數學等價橋樑。 |
| **2023** | **A. Gu & T. Dao**, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | arXiv | 導入輸入相依的選擇性離散化參數 $({\Delta }_{t},{B}_{t},{C}_{t})$ 與 SRAM 融合硬體感知平行掃描，首度讓線性時間 SSM 在語言建模規模化競爭 Transformer。 |
| **2024** | **T. Dao & A. Gu**, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* | ICML | 藉由半可分矩陣建立 SSM 與遮罩線性注意力的對偶理論（SSD），催生以分塊 Tensor Core GEMM 加速 2–8 倍的 Mamba-2 架構。 |
| **2024** | **S. Jelassi, D. Brandfonbrener, S. M. Kakade & E. Malach**, *Repeat After Me: Transformers are Better than State Space Models at Copying* | ICML | 從資訊論證明固定狀態 GSSM 在隨機字串複製上的狀態容量下界，並以實證揭示純 SSM 在上下文檢索與複製上相較 Transformer 的本質落差。 |
| **2024** | **O. Lieber et al.**, *Jamba: A Hybrid Transformer-Mamba Language Model*（含 Jamba-1.5 技術報告） | arXiv | 提出 1:7 比例交錯 Attention 與 Mamba 層（結合 MoE）的生產級混合架構，在維持 256K 精確檢索能力的同時將 KV Cache 壓縮 8–32 倍。 |

