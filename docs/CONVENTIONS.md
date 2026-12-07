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
