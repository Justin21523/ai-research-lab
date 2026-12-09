# AI Research Lab｜總憲章與最高工作原則（MASTER CHARTER）

最後更新：2026-12-09

## 1\. 最高執行原則：三層戰力優先順序（適用本次與未來所有專案）

1. **第一層（最高優先）：Gemini 網頁版、獨立 Notebooks 與 Google AI Pro 全套服務**  
   - 文獻調研、架構設計、資料與文件撰寫、基礎程式碼建立優先在此完成。  
   - 凡涉及本地建立目錄、新增／覆寫檔案或產出基礎程式碼（非複雜除錯與跨檔重構），優先由 Gemini 產出「完整可直接貼進 Linux 終端機執行的指令碼」直接落盤，不啟動 Coding Agent。  
2. **第二層（日常本地代理）：本地 Local Coding Agent**  
   - 確實需要掃描本地目錄、讀取多個本地檔案或執行常規局部修改時，優先交給本地部署的 Coding Agent。  
3. **第三層（最後防線／保險驗收）：付費 Coding Agent**  
   - 僅保留給高難度開發、複雜 Debug、跨模組重構或收尾階段的最終檢視（Review / Check）。  
   - **純 Gemini 系列專案**：僅用 Antigravity (`agy`)。  
   - **未來跨平台混合專案（Gemini \+ Claude）**：以 Claude Code 為主、Antigravity 為輔。

## 2\. Google AI Pro 全套服務利用矩陣

- **Gemini 網頁版**：Chat Mode 日常推理與產出 Linux 指令碼；Task Mode（Gemini Spark）處理跨步驟工作流；Deep Research 產出 `[DR]` 報告；Deep Think 留給高難度數學與架構審查；Canvas 做前端／視覺化原型；Gems 固化重複角色。  
- **獨立 Notebooks（300 來源/本）**：收錄 Markdown、PDF、Google Docs、網頁與 YouTube 連結；產出語音摘要（Audio Overview）、資訊圖表與跨文獻對照。  
- **Google Colab（200 CCU）**：與本地雙卡解耦的雲端 GPU 實驗室（T4/L4/A100），執行深度學習訓練、CUDA 隔離實驗、論文 OCR 與 Gradio 小工具。  
- **多媒體創作工具**：Nano Banana 2 / Pro（架構圖、視覺干擾測試集）、Veo（專案 Demo 短片、多模態控制組）、Lyria 3（無版權合成音訊測試樣本）。  
- **Google Workspace & Chrome & Live**：Sheets 追蹤超參數與 Evals；Chrome 側邊欄讀論文；手機端 Live 語音發想。

## 3\. 5 本 Notebooks 與目錄分流（本地 / GitHub / Google Drive 統一命名 `ai-research-lab`）

- `AI-Lab Hub｜總綱與研究索引` → `docs/`（總控台、`MASTER_STATUS.md`、`MASTER_CHARTER.md`、`PLAYBOOK.md`、`CONVENTIONS.md`）  
- `DL-Core｜神經網路、視覺、序列與生成` → `01_dl_core/`（ANN/MLP、CNN/ResNet/ViT、RNN/LSTM/Attention、AE/VAE/GAN/Diffusion、GNN、SSL）  
- `DL-Frontier｜強化學習與可解釋 AI` → `02_dl_frontier/`（MDP/DQN/PPO/SAC/MARL、視覺 XAI、LLM 機制可解釋性 Probing/SAE/Steering）  
- `LLM-Engine｜架構、微調、對齊與推論` → `03_llm_engine/`（Transformer/GQA/RoPE/MoE/Mamba、SFT/LoRA/QLoRA、RLHF/DPO/GRPO、量化與 Evals）  
- `LLM-Apps｜RAG、AI Agents 與多模態系統` → `04_llm_apps/`（OCR、混合檢索/Reranker/GraphRAG/RAGAS、Test-Time Compute、Function Calling/MCP、多代理）  
- **跨領域橋接目標**：(1) RNN/Attention → Transformer；(2) DRL (PPO) → LLM 對齊 (RLHF/GRPO)；(3) CNN Grad-CAM → LLM Activation Steering。

## 4\. 檔案格式、同步邊界與四階段推進

- **統一格式**：全專案以 `.md` 為單一真相來源（SSOT），本地 `git commit` 自動透過 `rclone` 1:1 同步至 `Google Drive/ai-research-lab/`，`git push` 同步至 Public GitHub。  
- **雲端隔離資料夾**：`00_papers_inbox/`、`01_papers_markdown/`、`02_datasets/`、`03_checkpoints/` 留在 Google Drive 與本地備份，不上傳 Public GitHub。  
- **命名規範**：`[Status]_主題.md`、`[DR]_YYYYMMDD_主題簡稱.md`、`[Paper]_YYYY_論文簡稱.md`、`[Lab]_編號_實驗名稱.md`。  
- **推進波次**：優先推進單卡 T4（16GB）可完整執行的實驗任務（第 1 波 `T1-1` \+ `T3-1` T4 基準 → `DL-Core T1-2` CNN/ResNet/ViT \+ Grad-CAM → `LLM-Engine T3-2` QLoRA 微調 → 第 2 波 `DL-Frontier T2-1` \+ `LLM-Apps T4-1` → 第 3 波三大跨類橋接實證 → 第 4 波 Gradio / Canvas 互動微應用）；需 L4/A100 之大顯存對照留待算力充裕時補測。  
- **程式碼檔案職責邊界**：`.ipynb` 僅限 Google Colab 雲端 GPU 實驗與工具（模型訓練、顯存基準、MinerU 4.x OCR、Gradio Demo）；`.py` 與 `.sh` 僅限本地自動化與輕量運算（論文下載、雙向同步、前處理與 STATUS 維護）。  
- **文獻取得雙軌制（Open Access 全程優先、付費牆資料庫最後壓軸）**：各波次優先透過本地 `00_tools/fetch_papers.py` 批次下載 100% Open Access 論文（arXiv / PMLR / OpenReview / ACL Anthology）並以 Colab T4 執行 MinerU 4.x OCR 轉檔；凡需透過臺大圖書館訂閱資料庫＋SSL VPN 取得之早期經典或付費牆文獻，一律列冊暫存並集中延後至全系列 Open Access 文獻與實驗完成後再一次性下載處理。

## 5\. Google Drive 自動轉原生 Google Docs 同步策略（已設定為一次到位全自動）

- **本地與 GitHub 維持 `.md`**：所有筆記、研究報告、`STATUS.md` 與文件在本地與 Public GitHub 一律使用 `.md`，確保 Git 版本控制、Linux 終端機腳本與 Coding Agent 正常運作。  
- **Commit 自動轉檔**：本 Repo 已綁定 `post-commit` Hook（`rclone sync` 搭配 `--drive-import-formats md --drive-export-formats md --drive-allow-import-name-change`）。每次 `git commit` 會自動在背景將 `.md` 轉存／原地更新為 Google Drive 的**原生 Google Docs**。  
- **Notebooks 匯入規範**：所有 Gemini Notebooks 一律從 Google Drive 匯入這些轉換後的原生 Google Docs，往後檔案更新時無需重新上傳。  
- **交辦原則**：任何檔案修改（無論由人、Local Agent 或付費 Agent 執行）結束後，必須執行 `git commit && git push` 以確保本地、GitHub、Google Drive（Google Docs）三方同步。  
- **Deep Research 落盤原則**：每次 Deep Research 皆於 Google Drive 對應目錄產生原生 Google Docs，並同步下載對應 `.html` 檔留存於本地對應目錄。  
- **雙向同步輔助工具與防覆蓋紀律**：統一透過本地 `00_tools/sync_lab.sh` 執行雙向同步（pull、push-all、push-assets、pull-assets）。若 Gemini 直接修改了 Google Drive 上的原生 Google Docs，本地端在進行下一次 git commit 前，必須先執行 `./00_tools/sync_lab.sh pull` 拉回更新，確認無誤後再執行 `./00_tools/sync_lab.sh push-all` 同步至 GitHub，避免本地 post-commit Hook 覆蓋雲端修改。