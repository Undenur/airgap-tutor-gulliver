#!/usr/bin/env bash
# Скачивает GGUF Qwen3.5-0.8B (только текстовая модель, без mmproj).
# Репозиторий и имена файлов — из src/config.py (единый источник правды).
#   bash scripts/download_model.sh            # Q5_K_M (по умолчанию для сабмита)
#   bash scripts/download_model.sh all        # Q8_0 + Q5_K_M + Q4_K_M (для bench)
#   bash scripts/download_model.sh Q4_K_M     # конкретная квантизация
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY=python

REPO=$("$PY" -c "import src.config as c; print(c.MODEL_REPO)")
DIR=$("$PY" -c "import src.config as c; print(c.MODEL_DIR)")
WHAT="${1:-Q5_K_M}"
if [ "$WHAT" = "all" ]; then
  QUANTS=$("$PY" -c "import src.config as c; print(' '.join(c.MODEL_FILES))")
else
  QUANTS="$WHAT"
fi
mkdir -p "$DIR"
for Q in $QUANTS; do
  FILE=$("$PY" -c "import src.config as c, sys; print(c.MODEL_FILES[sys.argv[1]])" "$Q")
  DEST="$DIR/$FILE"
  if [ -s "$DEST" ]; then echo "[skip] $DEST уже есть"; continue; fi
  URL="https://huggingface.co/$REPO/resolve/main/$FILE"
  echo "[get] $URL -> $DEST"
  curl -L --fail --retry 3 -C - -o "$DEST.part" "$URL"
  mv "$DEST.part" "$DEST"
done
ls -la "$DIR"
