#!/usr/bin/env python3
"""Подставляет реальные слоты (цель, данные, признак, формула, код) из sample/redteam во все шаблоны языка
и печатает уникальные результаты — для вычитки падежей и связок.
    python scripts/render_templates.py RU [--n 10]"""
import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as C, extract, templates  # noqa: E402


def slot_samples(lang, n):
    out = []
    for f in ("data/sample_check.csv", "data/redteam.csv"):
        for r in csv.DictReader(open(os.path.join(C.ROOT, f), encoding="utf-8")):
            if (r["language"].lower().startswith("k")) != (lang == C.LANG_KZ):
                continue
            sl = extract.extract(r["task"], lang).slots("nonsi")
            if sl.get("goal") or sl.get("d1"):
                out.append((r["id"], sl))
    return out[:n]


def walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from walk(v, path + (k,))
    else:
        yield path, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=[C.LANG_RU, C.LANG_KZ])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    samples = slot_samples(a.lang, a.n)
    seen = set()
    for path, vals in walk(templates.load(a.lang)):
        for v in vals:
            for line in (v if isinstance(v, list) else [v]):
                if not templates._SLOT_RE.search(line):
                    continue
                for rid, sl in samples:
                    need = set(templates._SLOT_RE.findall(line))
                    if not all(sl.get(k) or (k == "term" and sl.get("goal")) for k in need):
                        continue
                    sl2 = dict(sl, term=sl.get("goal"))
                    t = templates._fill(line, sl2)
                    if t not in seen:
                        seen.add(t)
                        print(f"{'.'.join(path)}\t{rid}\t{t}")


if __name__ == "__main__":
    main()
