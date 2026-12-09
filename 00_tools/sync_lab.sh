#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

REMOTE="${RCLONE_REMOTE:-}"
if [ -z "$REMOTE" ] && [ -f ".git/hooks/post-commit" ]; then
  REMOTE=$(grep -oE '[a-zA-Z0-9_-]+:ai-research-lab' .git/hooks/post-commit | head -n 1 | cut -d':' -f1 || true)
fi
if [ -z "$REMOTE" ]; then
  REMOTE=$(rclone listremotes | head -n 1 | tr -d ':')
fi
if [ -z "$REMOTE" ]; then
  echo "❌ 找不到 rclone remote，請設定環境變數 RCLONE_REMOTE 或檢查 rclone config。"
  exit 1
fi

ASSET_DIRS=("00_papers_inbox" "01_papers_markdown" "02_datasets" "03_checkpoints")

usage() {
  cat << USAGE
AI Research Lab 雙向同步輔助工具（Remote: ${REMOTE}:ai-research-lab）

用法：
  ./00_tools/sync_lab.sh pull                     # Google Drive → 本地（Google Docs 自動轉 .md，不覆蓋 .git）
  ./00_tools/sync_lab.sh push-all "提交訊息"      # 本地 → GitHub + Drive（含 git commit/push 與 4 個隔離資料夾）
  ./00_tools/sync_lab.sh push-assets              # 僅將本地 4 個隔離資料夾（PDF/OCR/資料集/權重）上傳至 Drive
  ./00_tools/sync_lab.sh pull-assets              # 僅將 Drive 4 個隔離資料夾（例如 Colab OCR 產出）拉回本地
USAGE
}

case "${1:-}" in
  pull)
    echo "⬇️ [Drive → 本地] 拉取最新文件與隔離資料夾（Google Docs → .md）..."
    rclone copy "${REMOTE}:ai-research-lab" . \
      --drive-export-formats md \
      --create-empty-src-dirs \
      --exclude ".git/**" \
      -P
    echo ""
    echo "📋 本地 Git 狀態檢查："
    git status -s
    echo "💡 若確認有來自 Drive 的實質更新（如新 DR 報告），請接著執行："
    echo "   ./00_tools/sync_lab.sh push-all \"sync: pull updates from Drive\""
    ;;

  push-assets)
    echo "⬆️ [本地 → Drive] 同步 4 個隔離資料夾（不上 GitHub）..."
    for d in "${ASSET_DIRS[@]}"; do
      mkdir -p "$d"
      rclone copy "$d/" "${REMOTE}:ai-research-lab/$d/" -P
    done
    echo "✅ 隔離資料夾上傳完成。"
    ;;

  pull-assets)
    echo "⬇️ [Drive → 本地] 拉取 4 個隔離資料夾（例如 Colab MinerU OCR 產出）..."
    for d in "${ASSET_DIRS[@]}"; do
      mkdir -p "$d"
      rclone copy "${REMOTE}:ai-research-lab/$d/" "$d/" -P
    done
    echo "✅ 隔離資料夾拉取完成。"
    ;;

  push-all)
    MSG="${2:-chore: sync ai-research-lab updates}"
    echo "⬆️ [本地 → GitHub + Drive] 提交程式碼與筆記..."
    git add .
    if ! git diff --cached --quiet; then
      git commit -m "$MSG"
      git push
    else
      echo "ℹ️ Git 無新變更可提交，跳過 commit/push。"
    fi
    echo "⬆️ [本地 → Drive] 同步 4 個隔離資料夾..."
    for d in "${ASSET_DIRS[@]}"; do
      mkdir -p "$d"
      rclone copy "$d/" "${REMOTE}:ai-research-lab/$d/" -P
    done
    echo "✅ 三方同步（本地 / GitHub / Google Drive）完成。"
    ;;

  *)
    usage
    exit 1
    ;;
esac
