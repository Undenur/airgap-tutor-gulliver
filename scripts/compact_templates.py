#!/usr/bin/env python3
"""Сокращает ru.yaml/kz.yaml параллельно до минимального набора разных конструкций: в каждом поле
остаётся первый вариант со слотами и первый без слотов. Пишет docs/kz_review_compact.md (id | KZ | смысл RU).
    python scripts/compact_templates.py [--write]"""
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import templates as T  # noqa: E402

DIR = os.path.dirname(T.__file__)


def needs(v):
    return T._needs(v)


def keep_idx(vals):
    slotted = [i for i, v in enumerate(vals) if needs(v)]
    plain = [i for i, v in enumerate(vals) if not needs(v)]
    return sorted(set(slotted[:1] + plain[:1]))


def compact(ru, kz):
    for sc in kz:
        for et in kz[sc]:
            for f in kz[sc][et]:
                idx = keep_idx(kz[sc][et][f])
                kz[sc][et][f] = [kz[sc][et][f][i] for i in idx]
                ru[sc][et][f] = [ru[sc][et][f][i] for i in idx]


def header(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.startswith("#"):
            break
        out.append(line)
    return "".join(out)


def dump(d, path):
    h = header(path)
    body = yaml.safe_dump(d, allow_unicode=True, sort_keys=False, width=1000, default_flow_style=None)
    open(path, "w", encoding="utf-8").write(h + body)


def review(ru, kz, path):
    rows = ["# KZ-шаблоны на вычитку носителю (компактный набор)", "",
            "Слоты в «…» подставляются из условия как есть (не склоняются): {goal} — что найти, {d1}/{d2} — данные, "
            "{feature} — признак, {f1} — формула, {code} — цикл. Правки: присылайте id → новый текст.", "",
            "| id | KZ | смысл (RU) |", "|---|---|---|"]
    from src import admit, pipeline
    for k, v in pipeline.PREFIX["KZ"].items():
        rows.append(f"| prefix.{k} | {v} | {pipeline.PREFIX['RU'][k]} |")
    for sc in kz:
        for et in kz[sc]:
            for f in kz[sc][et]:
                for i, (a, b) in enumerate(zip(kz[sc][et][f], ru[sc][et][f])):
                    a = a if isinstance(a, list) else [a]
                    b = b if isinstance(b, list) else [b]
                    for j, (x, y) in enumerate(zip(a, b)):
                        sid = f"{sc}.{et}.{f}.{i}" + (f".{j}" if len(a) > 1 else "")
                        rows.append(f"| {sid} | {x} | {y} |")
    for i, s in enumerate(admit.SAFE.get("KZ", [])):
        for f, t in s.items():
            for j, x in enumerate(t if isinstance(t, list) else [t]):
                y = admit.SAFE["RU"][i][f]
                y = y[j] if isinstance(y, list) else y
                rows.append(f"| safe.{i}.{f}.{j} | {x} | {y} |")
    open(path, "w", encoding="utf-8").write("\n".join(rows) + "\n")
    return len(rows) - 6


if __name__ == "__main__":
    ru, kz = T.load("RU"), T.load("KZ")
    if "--write" in sys.argv:
        compact(ru, kz)
        dump(ru, os.path.join(DIR, "ru.yaml"))
        dump(kz, os.path.join(DIR, "kz.yaml"))
    n = review(T.load("RU"), T.load("KZ"), os.path.join(T.C.ROOT, "docs", "kz_review_compact.md"))
    print("rows", n)
