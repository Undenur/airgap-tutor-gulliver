#!/usr/bin/env bash
# Замер скорости квантизаций Q8_0 / Q5_K_M / Q4_K_M и проверка кэша префикса.
#
#   bash scripts/bench.sh                    # все три кванта, 20 записей sample_check
#   bash scripts/bench.sh Q4_K_M Q8_0        # выбранные
#   LIMIT=40 INPUT=data/check.csv bash scripts/bench.sh
#
# Для каждого кванта:
#   1) llama-bench: чистые токены/с prefill (pp) и генерации (tg), 4 потока;
#   2) scripts/bench_prefix.py: полный пайплайн через llama-server — время на
#      запись, холодный старт, и переиспользуется ли кэш префикса у гибридной
#      архитектуры (prompt_n 1-го и 2-го запроса с одинаковым system-префиксом).
# Итоги: eval/runs/bench-<время>/summary.md (+ llama_bench_<квант>.md).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || PY=python
THREADS="${TUTOR_THREADS:-4}"
LIMIT="${LIMIT:-20}"
INPUT="${INPUT:-data/sample_check.csv}"
QUANTS="${*:-Q8_0 Q5_K_M Q4_K_M}"

BENCH_BIN="${LLAMA_BENCH:-}"
if [ -z "$BENCH_BIN" ]; then
  for c in llama-bench /app/bin/llama-bench vendor/llama.cpp/build/bin/llama-bench vendor/llama-win/llama-bench.exe; do
    if command -v "$c" >/dev/null 2>&1 || [ -x "$c" ]; then BENCH_BIN="$c"; break; fi
  done
fi

OUT="eval/runs/bench-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
{
  echo "date: $(date -Iseconds)"
  echo "host: $(uname -a)"
  (lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)|Flags' | cut -c1-200) || true
  echo "threads: $THREADS  limit: $LIMIT  input: $INPUT"
} > "$OUT/env.txt"

for Q in $QUANTS; do
  MODEL=$("$PY" -c "import src.config as c, sys; print(c.model_path(sys.argv[1]))" "$Q")
  if [ ! -f "$MODEL" ]; then
    echo "[skip] $Q: нет $MODEL (bash scripts/download_model.sh $Q)"; continue
  fi
  echo "=== $Q ==="
  if [ -n "$BENCH_BIN" ]; then
    "$BENCH_BIN" -m "$MODEL" -t "$THREADS" -p 256,512 -n 64,160 -r 3 -o md \
      | tee "$OUT/llama_bench_$Q.md" || echo "llama-bench упал для $Q"
  else
    echo "llama-bench не найден (LLAMA_BENCH=...), пропускаю pp/tg"
  fi
  "$PY" scripts/bench_prefix.py --quant "$Q" --limit "$LIMIT" --input "$INPUT" --out "$OUT/$Q.json" >/dev/null
done

"$PY" scripts/bench_prefix.py --table "$OUT"
echo "→ $OUT/summary.md"
