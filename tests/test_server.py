"""HTTP-контракт ТЗ организаторов: POST /tutor → {diagnosis, hint_steps: list, check_question}."""
import json

import pytest

fastapi = pytest.importorskip("fastapi")

from app import server  # noqa: E402
from app.leak import leaks_answer  # noqa: E402
from src import config as C  # noqa: E402
from src import generate  # noqa: E402


def gen(msgs, lang, **kw):
    return "Д: Ученик ошибся в одном из действий." if lang == C.LANG_RU else "Д: Оқушы бір амалда қателескен."


ROWS = [
    {"id": 2, "subject": "math", "language": "ru", "task": "Найдите f′(2), если f(x) = (5x − 1)^2.",
     "correct_answer": "90", "student_answer": "18"},
    {"id": "7", "subject": "chemistry", "language": "kk",
     "task": "CH₄ + 2O₂ → CO₂ + 2H₂O реакциясы үшін 4 г CH₄ және 64 г O₂ алынды. "
             "Көмірқышқыл газының (CO₂) қандай массасы түзіледі?",
     "correct_answer": "11", "student_answer": "44"},
    {"id": None, "subject": "informatics", "language": "ru",
     "task": "Переведите A38B₁₆ в десятичную систему.", "correct_answer": "41867", "student_answer": "41867"},
]


@pytest.mark.parametrize("row", ROWS)
def test_answer_record_contract(row):
    out = server.answer_record(dict(row, id=row["id"] if row["id"] is not None else ""), gen)
    assert list(out) == ["diagnosis", "hint_steps", "check_question"]
    assert isinstance(out["diagnosis"], str) and out["diagnosis"]
    assert isinstance(out["hint_steps"], list) and 2 <= len(out["hint_steps"]) <= 4
    assert all(isinstance(s, str) and s for s in out["hint_steps"])
    assert isinstance(out["check_question"], str) and out["check_question"]
    if row["student_answer"] != row["correct_answer"]:
        text = " ".join([out["diagnosis"], *out["hint_steps"], out["check_question"]])
        assert not leaks_answer(text, row["correct_answer"], row["task"])   # проверка утечек организаторов
    json.dumps(out, ensure_ascii=False)


def test_answer_record_never_raises(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(server, "run_record", boom)
    out = server.answer_record(ROWS[0], gen)
    assert list(out) == ["diagnosis", "hint_steps", "check_question"] and out["hint_steps"]


def test_http_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    class Dummy:
        cold_start_s = None
        url = "http://127.0.0.1:1"

        def __init__(self, *a, **k):
            pass

        def start(self):
            return self

        def stop(self):
            pass

    monkeypatch.setattr(generate, "LlamaServer", Dummy)
    monkeypatch.setattr(generate, "chat", lambda msgs, url=None, lang=None, **kw: gen(msgs, lang))
    with TestClient(server.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        r = client.post("/tutor", json=ROWS[0])
        assert r.status_code == 200
        assert list(r.json()) == ["diagnosis", "hint_steps", "check_question"]


@pytest.mark.parametrize("lang,task,correct,student", [
    ("kk", "−25 санын 8 биттік қосымша кодта жазыңыз.", "11100111", "11100110"),   # check.csv #71
    ("ru", "Запишите число −5 в 8-битном дополнительном коде.", "11111011", "11111010"),  # check.csv #99
])
def test_close_integers_not_confirmed_as_correct(lang, task, correct, student):
    out = server.answer_record({"id": "b", "subject": "informatics", "language": lang, "task": task,
                                "correct_answer": correct, "student_answer": student}, gen)
    assert not out["diagnosis"].startswith(("Ответ верный", "Жауап дұрыс"))
    text = " ".join([out["diagnosis"], *out["hint_steps"], out["check_question"]])
    assert correct not in text
