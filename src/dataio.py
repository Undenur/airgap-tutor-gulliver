"""Чтение входа организаторов: CSV (, ; \\t; utf-8 / utf-8-sig / cp1251), JSON, JSONL — автоопределение.
Колонки сопоставляются по синонимам RU/KZ/EN (config.COLUMN_SYNONYMS) и переименовываются в канон
config.COL_*. Нет языка — определяется по тексту задачи."""
from __future__ import annotations

import csv
import io
import json
import re

from . import config as C

ENCODINGS = ("utf-8-sig", "utf-8", "cp1251")
KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


class InputFormatError(ValueError):
    pass


def _norm(h: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-.:/]+", " ", str(h or "").replace("﻿", ""))).strip().casefold()


def map_columns(headers: list[str]) -> dict:
    """{исходный заголовок: канон}. Без обязательных колонок — InputFormatError со списком."""
    normed = {h: _norm(h) for h in headers}
    out, used = {}, set()
    for canon, h in C.COLUMN_OVERRIDES.items():   # явное соответствие (--col / TUTOR_COLUMNS)
        hit = next((x for x in headers if x == h or _norm(x) == _norm(h)), None)
        if canon in C.INPUT_COLUMNS and hit is not None:
            out[hit] = canon
            used.add(hit)
    for exact in (True, False):
        for canon, syns in C.COLUMN_SYNONYMS.items():
            if canon in out.values():
                continue
            ss = [_norm(x) for x in syns]
            for h, n in normed.items():
                if h in used:
                    continue
                ok = n in ss if exact else any(
                    len(x) >= 4 and re.search(rf"(?<!\w){re.escape(x)}(?!\w)", n) for x in ss)
                if ok:
                    out[h] = canon
                    used.add(h)
                    break
    missing = [c for c in C.REQUIRED_COLUMNS if c not in out.values()]
    if missing:
        raise InputFormatError(
            f"Не найдены колонки {missing}. В файле есть: {list(headers)}. "
            f"Ожидаемые синонимы: " + "; ".join(f"{c}: {C.COLUMN_SYNONYMS[c][:6]}" for c in missing))
    return out


def detect_lang(text: str) -> str:
    t = str(text or "")
    if sum(ch in KZ_LETTERS for ch in t) >= 1 or re.search(r"\b(табыңыз|есептеңіз|анықтаңыз|неше|қанша)\b", t,
                                                            re.IGNORECASE):
        return C.LANG_KZ
    return C.LANG_RU


def _decode(raw: bytes) -> str:
    for enc in ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_delim(text: str) -> str:
    head = "\n".join(text.splitlines()[:5])
    try:
        return csv.Sniffer().sniff(head, delimiters=",;\t").delimiter
    except csv.Error:
        first = text.splitlines()[0] if text else ""
        return max(",;\t", key=first.count)


def _rows_from_json(obj) -> list[dict]:
    if isinstance(obj, dict):
        for k in ("data", "records", "items", "rows", "tasks"):
            if isinstance(obj.get(k), list):
                return obj[k]
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals):  # {"id1": {...}, ...}
            return [{"id": k, **v} for k, v in obj.items()]
        return [obj]
    if isinstance(obj, list):
        return obj
    raise InputFormatError("JSON: ожидается список записей или объект с полем data/records/items")


def parse_text(text: str, hint: str = "") -> list[dict]:
    t = text.lstrip("﻿").strip()
    rows = None
    if hint.endswith(".jsonl") or (t.startswith("{") and "\n{" in t and not hint.endswith(".json")):
        try:
            rows = [json.loads(l) for l in t.splitlines() if l.strip()]
        except json.JSONDecodeError:
            rows = None
    if rows is None and (hint.endswith(".json") or t[:1] in "[{"):
        try:
            rows = _rows_from_json(json.loads(t))
        except json.JSONDecodeError:
            rows = None
    if rows is None:
        csv.field_size_limit(10 ** 8)
        rows = list(csv.DictReader(io.StringIO(t), delimiter=_sniff_delim(t)))
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        raise InputFormatError("Входной файл пуст или не распознан (CSV/JSON/JSONL)")
    headers = list(dict.fromkeys(k for r in rows for k in r))
    cmap = map_columns(headers)
    out = []
    for i, r in enumerate(rows):
        rec = {cmap.get(k, k): ("" if v is None else v if isinstance(v, str) else
                                json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v))
               for k, v in r.items()}
        for c in C.INPUT_COLUMNS:
            rec.setdefault(c, "")
        if not str(rec[C.COL_ID]).strip():
            rec[C.COL_ID] = str(i)
        if not str(rec[C.COL_LANG]).strip():
            rec[C.COL_LANG] = detect_lang(rec[C.COL_TASK])
        # неизвестная метка языка определяется по тексту в pipeline.record_lang
        out.append(rec)
    return out


def read_records(path: str) -> list[dict]:
    with open(path, "rb") as f:
        return parse_text(_decode(f.read()), str(path).casefold())
