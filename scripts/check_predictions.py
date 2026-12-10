#!/usr/bin/env python3
"""Сценарий организатора: проверка файла ответов predict.py.
    python scripts/check_predictions.py --input data/sample_check.csv --output out.csv
Файл есть, число строк = числу входных записей, id совпадают, каждая запись — валидный JSON
ровно с ключами config.OUT_KEYS, непустые строки, шагов MIN_STEPS..MAX_STEPS. Код выхода 1 при ошибке."""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as C  # noqa: E402
from src.dataio import read_records  # noqa: E402


def load_outputs(path, ids=None):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(x) for x in f if x.strip()]
        out = []
        for i, d in enumerate(rows):
            if isinstance(d.get(C.OUT_COL_JSON), dict):            # jsonl-nested
                out.append((str(d.get(C.OUT_COL_ID)), d[C.OUT_COL_JSON], d))
            elif C.OUT_COL_ID not in d:                             # jsonl3: ровно 3 ключа, порядок входа
                out.append((ids[i] if ids and i < len(ids) else str(i), d, d))
            else:
                out.append((str(d.get(C.OUT_COL_ID)), {k: d.get(k) for k in C.OUT_KEYS}, d))
        return out
    csv.field_size_limit(10 ** 8)
    with open(path, encoding="utf-8", newline="") as f:
        return [(r[C.OUT_COL_ID], json.loads(r[C.OUT_COL_JSON]), r) for r in csv.DictReader(f)]


def check(inp, out):
    errs = []
    if not os.path.isfile(out):
        return [f"нет файла {out}"]
    recs = read_records(inp)
    try:
        outs = load_outputs(out, [str(r[C.COL_ID]) for r in recs])
    except Exception as e:  # noqa: BLE001
        return [f"не читается: {type(e).__name__}: {e}"]
    if len(outs) != len(recs):
        errs.append(f"строк {len(outs)} ≠ записей {len(recs)}")
    want = [str(r[C.COL_ID]) for r in recs]
    if [o[0] for o in outs] != want:
        errs.append("id/порядок не совпадают со входом")
    for rid, obj, _ in outs:
        if not isinstance(obj, dict) or set(obj) != set(C.OUT_KEYS):
            errs.append(f"{rid}: ключи {list(obj) if isinstance(obj, dict) else type(obj)}")
            continue
        steps = obj[C.OUT_STEPS]
        if C.STEPS_AS_LIST:
            if not isinstance(steps, list) or not C.MIN_STEPS <= len(steps) <= C.MAX_STEPS \
                    or not all(isinstance(s, str) and s.strip() for s in steps):
                errs.append(f"{rid}: шаги {steps!r}")
        for k in (C.OUT_DIAGNOSIS, C.OUT_QUESTION):
            if not isinstance(obj[k], str) or not obj[k].strip():
                errs.append(f"{rid}: пустое поле {k}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    e = check(a.input, a.output)
    for x in e[:50]:
        print("FAIL:", x)
    print("OK" if not e else f"{len(e)} ошибок", f"({a.output})")
    sys.exit(1 if e else 0)
