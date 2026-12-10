"""RAG по эталонам train.csv: тема находится по условию, поля проходят Файрвол/admit, модель не зовётся."""
import csv
import inspect
import os

import pytest

from app.leak import leaks_answer
from src import config as C
from src import rag
from src.pipeline import map_subject, record_lang, run_record

CHECK = os.path.join(C.ROOT, "data", "check.csv")
pytestmark = pytest.mark.skipif(not (os.path.isfile(rag.TRAIN_PATH) and os.path.isfile(CHECK)),
                                reason="нет data/train.csv / data/check.csv")


def _rows():
    with open(CHECK, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_lookup_never_sees_reference():
    assert list(inspect.signature(rag.lookup).parameters) == ["task", "lang", "subject", "student_correct"]


def test_topic_found_for_check_records():
    ok = 0
    rows = _rows()
    for r in rows:
        lang = record_lang({C.COL_LANG: r["language"], C.COL_TASK: r["task"]})
        h = rag.lookup(r["task"], lang, map_subject(r["subject"]), r["is_correct"] == "true")
        ok += bool(h) and h.topic == r["topic"]
    assert ok >= 0.9 * len(rows)


def test_unknown_topic_falls_back():
    assert rag.lookup("Сколько будет 2 + 2, если считать на пальцах одной руки?", C.LANG_RU, "math", False) is None


@pytest.mark.parametrize("r", _rows()[::5] if os.path.isfile(CHECK) else [])
def test_rag_records_pass_gates(r):
    rec = {k: r[k] for k in ("id", "subject", "language", "task", "correct_answer", "student_answer")}
    calls = []
    tr = run_record(rec, lambda *a, **k: calls.append(1) or "Д: Ученик ошибся в одном из действий.")
    out = tr.final
    assert not tr.admit and not tr.leak_after
    if tr.rag:
        assert not calls
    text = " ".join([out[C.OUT_DIAGNOSIS], *out[C.OUT_STEPS], out[C.OUT_QUESTION]])
    if r["is_correct"] != "true":
        assert not leaks_answer(text, r["correct_answer"], r["task"])
        assert not out[C.OUT_DIAGNOSIS].startswith(("Верно", "Дұрыс", "Ответ верный", "Жауап дұрыс"))
