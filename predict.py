#!/usr/bin/env python3
"""Точка входа для организаторов.

    python predict.py --input data/check.csv --output predictions.csv
    python predict.py --input data/check.csv --output predictions.jsonl --format jsonl

Сам поднимает llama-server (если тот не запущен), ждёт health-check и гасит
его в конце. Ошибка на одной записи не роняет прогон — пишется запасной ответ.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import config as C  # noqa: E402
from src.dataio import InputFormatError, read_records  # noqa: E402
from src.generate import LlamaServer  # noqa: E402
from src.pipeline import predict_one, processing_order, to_json  # noqa: E402


def read_csv(path: str) -> list[dict]:
    """CSV/JSON/JSONL с автоопределением формата, кодировки, разделителя и колонок (src/dataio.py)."""
    return read_records(path)


def write_outputs(path: str, rows: list[dict], outputs: list[dict], fmt: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if fmt == "jsonl":
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r, o in zip(rows, outputs):
                rec = {C.OUT_COL_ID: r[C.COL_ID], **{k: o[k] for k in C.OUT_KEYS}}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return
    cols = [C.OUT_COL_ID, C.OUT_COL_JSON]
    if C.OUTPUT_ALSO_FLAT_COLUMNS:
        cols += C.OUT_KEYS
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r, o in zip(rows, outputs):
            rec = {C.OUT_COL_ID: r[C.COL_ID], C.OUT_COL_JSON: to_json(o)}
            if C.OUTPUT_ALSO_FLAT_COLUMNS:
                for k in C.OUT_KEYS:
                    v = o[k]
                    rec[k] = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
            w.writerow(rec)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ИИ-репетитор: CSV → ответы (JSON на запись)")
    ap.add_argument("--input", "-i", required=True)
    ap.add_argument("--output", "-o", required=True)
    ap.add_argument("--format", choices=["csv", "jsonl"], default=None,
                    help=f"по умолчанию config.OUTPUT_FORMAT={C.OUTPUT_FORMAT}")
    ap.add_argument("--model", default=None, help="путь к GGUF (по умолчанию из config)")
    ap.add_argument("--port", type=int, default=C.SERVER_PORT)
    ap.add_argument("--server-log", default=None, help="куда писать лог llama-server")
    args = ap.parse_args(argv)
    fmt = args.format or ("jsonl" if args.output.endswith(".jsonl") else C.OUTPUT_FORMAT)

    try:
        rows = read_csv(args.input)
    except InputFormatError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    outputs: list[dict] = [{} for _ in rows]
    with LlamaServer(model=args.model, port=args.port, log_path=args.server_log) as srv:
        if srv.cold_start_s is not None:
            print(f"[server] готов за {srv.cold_start_s:.1f} c", file=sys.stderr)
        from src import generate
        url = srv.url

        def gen(msgs, lang, **kw):   # kw: seed, temperature, max_tokens, t_max_predict_ms (бюджет)
            return generate.chat(msgs, url=url, lang=lang, **kw)

        for i, j in enumerate(processing_order(rows), 1):
            outputs[j] = predict_one(rows[j], gen)
            if i % 10 == 0 or i == len(rows):
                el = time.perf_counter() - t0
                print(f"[{i}/{len(rows)}] {el:.1f} c, {el / i:.2f} c/запись", file=sys.stderr)
    write_outputs(args.output, rows, outputs, fmt)
    print(f"[done] {len(outputs)} записей → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
