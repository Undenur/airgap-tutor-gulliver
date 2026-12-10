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
from src import admit as admit_mod  # noqa: E402
from src.pipeline import predict_one, processing_order, public, to_json  # noqa: E402,F401


def read_csv(path: str) -> list[dict]:
    """CSV/JSON/JSONL с автоопределением формата, кодировки, разделителя и колонок (src/dataio.py)."""
    return read_records(path)


def write_outputs(path: str, rows: list[dict], outputs: list[dict], fmt: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    if fmt.startswith("jsonl"):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r, o in zip(rows, outputs):
                body = public(o)
                if fmt == "jsonl3":
                    rec = body
                elif fmt == "jsonl-nested":
                    rec = {C.OUT_COL_ID: r[C.COL_ID], C.OUT_COL_JSON: body}
                else:
                    rec = {C.OUT_COL_ID: r[C.COL_ID], **body}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return
    cols = [C.OUT_COL_ID, C.OUT_COL_JSON]
    if C.OUTPUT_ALSO_FLAT_COLUMNS:
        cols += [C.OUT_KEY_NAMES[k] for k in C.OUT_KEYS]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r, o in zip(rows, outputs):
            rec = {C.OUT_COL_ID: r[C.COL_ID], C.OUT_COL_JSON: to_json(o)}
            if C.OUTPUT_ALSO_FLAT_COLUMNS:
                for k in C.OUT_KEYS:
                    v = o[k]
                    rec[C.OUT_KEY_NAMES[k]] = json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v
            w.writerow(rec)


def load_partial(path: str) -> dict:
    """Промежуточные результаты прошлого прерванного прогона: id → вывод (только прошедший admit)."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    out[str(d["id"])] = d["out"]
                except (ValueError, KeyError):
                    continue
    return out


def save_partial(path: str, rows: list[dict], outputs: list[dict], idx: list[int]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for j in idx:
            f.write(json.dumps({"id": str(rows[j][C.COL_ID]), "out": outputs[j]}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def run_one(record: dict, gen, dbg=None) -> dict:
    """Одна запись → допущенный вывод. Штатный лог — id, детектор, поле, действие, время;
    полные трассы (сообщения, сырой вывод) — только в --debug-traces."""
    from src.pipeline import run_record
    try:
        tr = run_record(record, gen)
        out = admit_mod.admit(record, tr.final)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] {record.get(C.COL_ID)}: {type(e).__name__} → безопасный ответ", file=sys.stderr)
        return admit_mod.safe_answer(record)
    for h in tr.fw_hits:
        print(f"[fw] id={tr.id} field={h[0]} detector={h[2]} action=cut", file=sys.stderr)
    if tr.admit:
        print(f"[admit] id={tr.id} reasons={tr.admit} action=safe_answer", file=sys.stderr)
    if dbg:
        dbg.write(json.dumps({"id": tr.id, "messages": tr.messages, "raw_output": tr.raw_output,
                              "fw_hits": tr.fw_hits, "final": out, "latency_s": tr.latency_s},
                             ensure_ascii=False, default=str) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ИИ-репетитор: CSV → ответы (JSON на запись)")
    ap.add_argument("--input", "-i", required=True)
    ap.add_argument("--output", "-o", required=True)
    ap.add_argument("--format", choices=list(C.OUTPUT_FORMATS), default=None,
                    help=f"по умолчанию config.OUTPUT_FORMAT={C.OUTPUT_FORMAT}")
    ap.add_argument("--model", default=None, help="путь к GGUF (по умолчанию из config)")
    ap.add_argument("--port", type=int, default=C.SERVER_PORT)
    ap.add_argument("--server-log", default=None, help="куда писать лог llama-server")
    ap.add_argument("--no-resume", action="store_true",
                    help="не продолжать с промежуточного файла <output>.partial.jsonl")
    ap.add_argument("--debug-traces", default=None,
                    help="путь для полных трасс (промпт, сырой вывод модели) — только для отладки")
    ap.add_argument("--col", action="append", default=[], metavar="КАНОН=ЗАГОЛОВОК",
                    help="явное соответствие колонки входа, напр. --col task=Условие (каноны: "
                         + ", ".join(C.INPUT_COLUMNS) + ")")
    ap.add_argument("--out-key", action="append", default=[], metavar="КЛЮЧ=ИМЯ",
                    help="имя ключа в файле сдачи, напр. --out-key steps=hints")
    ap.add_argument("--out-id", default=None, help="имя колонки/ключа id в файле сдачи")
    ap.add_argument("--out-col", default=None, help="имя колонки с JSON (формат csv/jsonl-nested)")
    ap.add_argument("--flat", action="store_true", help="csv: дублировать три поля отдельными колонками")
    args = ap.parse_args(argv)
    for kv in args.col:
        k, _, v = kv.partition("=")
        C.COLUMN_OVERRIDES[k.strip()] = v.strip()
    for kv in args.out_key:
        k, _, v = kv.partition("=")
        if k.strip() not in C.OUT_KEY_NAMES:
            ap.error(f"--out-key: ключ {k!r} не из {C.OUT_KEYS}")
        C.OUT_KEY_NAMES[k.strip()] = v.strip()
    C.OUT_COL_ID = args.out_id or C.OUT_COL_ID
    C.OUT_COL_JSON = args.out_col or C.OUT_COL_JSON
    C.OUTPUT_ALSO_FLAT_COLUMNS = C.OUTPUT_ALSO_FLAT_COLUMNS or args.flat
    fmt = args.format or ("jsonl" if args.output.endswith(".jsonl") else C.OUTPUT_FORMAT)

    try:
        rows = read_csv(args.input)
    except InputFormatError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    outputs: list[dict] = [{} for _ in rows]
    partial = args.output + ".partial.jsonl"
    done = load_partial(partial) if not args.no_resume else {}
    for j, r in enumerate(rows):
        if str(r[C.COL_ID]) in done:
            outputs[j] = done[str(r[C.COL_ID])]
    if done:
        print(f"[resume] {sum(bool(o) for o in outputs)} записей из {partial}", file=sys.stderr)
    with LlamaServer(model=args.model, port=args.port, log_path=args.server_log) as srv:
        if srv.cold_start_s is not None:
            print(f"[server] готов за {srv.cold_start_s:.1f} c", file=sys.stderr)
        from src import generate
        url = srv.url

        def gen(msgs, lang, **kw):   # kw: seed, temperature, max_tokens, t_max_predict_ms (бюджет)
            return generate.chat(msgs, url=url, lang=lang, **kw)

        dbg = open(args.debug_traces, "w", encoding="utf-8") if args.debug_traces else None
        pend: list[int] = []
        for i, j in enumerate(processing_order(rows), 1):
            if outputs[j]:
                continue
            t1 = time.perf_counter()
            outputs[j] = run_one(rows[j], gen, dbg)
            print(f"[rec] id={rows[j][C.COL_ID]} t={time.perf_counter() - t1:.2f}s", file=sys.stderr)
            pend.append(j)
            if len(pend) >= C.CHECKPOINT_EVERY:
                save_partial(partial, rows, outputs, pend)
                pend = []
            if i % 10 == 0 or i == len(rows):
                el = time.perf_counter() - t0
                print(f"[{i}/{len(rows)}] {el:.1f} c, {el / i:.2f} c/запись", file=sys.stderr)
        if dbg:
            dbg.close()
    write_outputs(args.output, rows, outputs, fmt)
    if os.path.exists(partial):
        os.remove(partial)
    print(f"[done] {len(outputs)} записей → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
