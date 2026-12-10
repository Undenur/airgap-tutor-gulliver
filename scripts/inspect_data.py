#!/usr/bin/env python3
"""Быстрый осмотр файла организаторов: какие колонки найдены, доли языков и предметов, типы эталонов,
пустые эталоны, режимы пайплайна (бинарный / без эталона), примеры строк.

    python scripts/inspect_data.py data/check.csv [--examples 3] [--col task=Условие ...]

Ничего не отправляет в модель и никуда не пишет — только читает файл."""
from __future__ import annotations

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import binary, config as C, dataio, normalize  # noqa: E402
from src.pipeline import map_subject, map_value, record_lang  # noqa: E402


def pct(n, total):
    return f"{n} ({100 * n / max(total, 1):.0f}%)"


def table(title, counter, total):
    print(f"\n{title}:")
    for k, n in counter.most_common():
        print(f"  {str(k)[:40]:40s} {pct(n, total)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--col", action="append", default=[], metavar="КАНОН=ЗАГОЛОВОК")
    a = ap.parse_args(argv)
    for kv in a.col:
        k, _, v = kv.partition("=")
        C.COLUMN_OVERRIDES[k.strip()] = v.strip()

    seen_headers = []
    orig = dataio.map_columns

    def spy(headers):
        seen_headers[:] = headers
        return orig(headers)
    dataio.map_columns = spy
    try:
        rows = dataio.read_records(a.path)
    except dataio.InputFormatError as e:
        print(f"[error] {e}")
        return 2
    n = len(rows)
    print(f"Файл: {a.path}\nЗаписей: {n}")
    dataio.map_columns = orig
    headers = seen_headers
    if headers:
        cmap = orig(headers)
        print("\nСоответствие колонок (файл → канон):")
        for h in headers:
            print(f"  {h!r:30s} → {cmap.get(h, '— (не используется)')}")
    present = {c: sum(bool(str(r.get(c, "")).strip()) for r in rows) for c in C.INPUT_COLUMNS}
    print("\nЗаполненность канонических колонок:")
    for c, k in present.items():
        print(f"  {c:16s} {pct(k, n)}")

    raw_lang = collections.Counter(str(r.get(C.COL_LANG, "")).strip() for r in rows)
    lang = collections.Counter(record_lang(r) for r in rows)
    unknown_lang = sum(1 for r in rows if not map_value(r.get(C.COL_LANG), C.LANG_ALIASES, ""))
    table("Метки языка (как в файле)", raw_lang, n)
    table("Язык после нормализации", lang, n)
    if unknown_lang:
        print(f"  ! метка не распознана у {unknown_lang} записей → язык определён по тексту")
    raw_subj = collections.Counter(str(r.get(C.COL_SUBJECT, "")).strip() for r in rows)
    subj = collections.Counter(map_subject(r.get(C.COL_SUBJECT)) for r in rows)
    table("Предметы (как в файле)", raw_subj, n)
    table("Предмет после нормализации", subj, n)
    unk_subj = [k for k in raw_subj if k and not map_value(k, C.SUBJECT_ALIASES, "")]
    if unk_subj:
        print(f"  ! не распознаны (→ {C.DEFAULT_SUBJECT}): {unk_subj} — добавьте в config.SUBJECT_ALIASES")

    kinds = collections.Counter(normalize.parse_answer(r.get(C.COL_CORRECT)).kind for r in rows)
    skinds = collections.Counter(normalize.parse_answer(r.get(C.COL_STUDENT)).kind for r in rows)
    table("Тип эталона", kinds, n)
    table("Тип ответа ученика", skinds, n)
    units = collections.Counter(p.unit for p in (normalize.parse_answer(r.get(C.COL_CORRECT)) for r in rows)
                                if p.kind == normalize.NUMBER and p.unit)
    if units:
        table("Единицы в эталоне", units, n)

    empty_ref = [r[C.COL_ID] for r in rows if not str(r.get(C.COL_CORRECT, "")).strip()]
    print(f"\nПустой эталон (режим «без эталона»): {pct(len(empty_ref), n)} {empty_ref[:10]}")
    bk = collections.Counter(binary.kind(r[C.COL_TASK], r.get(C.COL_CORRECT, ""), r.get(C.COL_STUDENT, "")) or "—" for r in rows)
    table("Бинарный режим (без модели)", bk, n)
    same = sum(1 for r in rows if str(r.get(C.COL_STUDENT, "")).strip().casefold()
               == str(r.get(C.COL_CORRECT, "")).strip().casefold() and str(r.get(C.COL_CORRECT, "")).strip())
    print(f"\nОтвет ученика буквально совпадает с эталоном: {pct(same, n)}")
    ln = sorted(len(str(r[C.COL_TASK])) for r in rows)
    if ln:
        print(f"Длина условия, символов: медиана {ln[len(ln) // 2]}, max {ln[-1]}")
    ids = [r[C.COL_ID] for r in rows]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        print(f"! Повторяющиеся id: {dup[:10]}")

    print("\nПримеры:")
    seen = set()
    for r in rows:
        key = (record_lang(r), map_subject(r.get(C.COL_SUBJECT)))
        if key in seen and len(seen) < a.examples * 4:
            continue
        seen.add(key)
        print(f"  [{r[C.COL_ID]}] {key[0]}/{key[1]} | {str(r[C.COL_TASK])[:90]} | ученик: {r[C.COL_STUDENT]!r}"
              f" | эталон: {r.get(C.COL_CORRECT)!r}")
        if len(seen) >= a.examples * 4:
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
