# 命名與同步規範

最後更新：2026-12-07

## 1. 檔案命名前綴

- `[Status]_主題.md`：進度與狀態文件
- `[DR]_YYYYMMDD_主題簡稱.md`：Deep Research 報告
- `[Paper]_YYYY_論文簡稱.md`：論文筆記
- `[Lab]_編號_實驗名稱.md`：實驗紀錄

## 2. Public Repo 資料邊界

- **上 GitHub**：程式碼、設定、自撰筆記、Deep Research 報告、小圖表
- **留 Google Drive（並本地備份）**：原始 PDF、完整 OCR 文獻、資料集、模型權重
- **API Keys**：僅放 Colab Secrets 或本地 `.env`（已被 `.gitignore` 排除）

## 3. 每次實驗必備四件套

1. 程式碼版本（Git Commit Hash）
2. 超參數 JSON（`run_metadata.json`）
3. 指標圖表（PNG）
4. 結論摘要寫入分線 `STATUS.md`

## 4. 一致性同步規則

- 以 GitHub Markdown 為單一真相來源（SSOT）
- 每個分線完成小任務即更新該分線 `STATUS.md`
- 每完成 1–2 個任務更新 `docs/MASTER_STATUS.md`，並覆蓋匯入 `AI-Lab Hub`

## 5. Google Drive 自動轉原生 Google Docs 同步策略（已設定為一次到位全自動）
- **本地與 GitHub 維持 `.md`**：所有筆記、研究報告、`STATUS.md` 與文件在本地與 Public GitHub 一律使用 `.md`，確保 Git 版本控制、Linux 終端機腳本與 Coding Agent 正常運作。
- **Commit 自動轉檔**：本 Repo 已綁定 `post-commit` Hook（`rclone sync` 搭配 `--drive-import-formats md --drive-export-formats md --drive-allow-import-name-change`）。每次 `git commit` 會自動在背景將 `.md` 轉存／原地更新為 Google Drive 的**原生 Google Docs**。
- **Notebooks 匯入規範**：所有 Gemini Notebooks 一律從 Google Drive 匯入這些轉換後的原生 Google Docs，往後檔案更新時無需重新上傳。
- **交辦原則**：任何檔案修改（無論由人、Local Agent 或付費 Agent 執行）結束後，必須執行 `git commit && git push` 以確保本地、GitHub、Google Drive（Google Docs）三方同步。

