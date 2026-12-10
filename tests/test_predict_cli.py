"""predict.py: форматы файла сдачи, промежуточные сбросы и возобновление, проверка организатора."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import predict  # noqa: E402
from src import config as C  # noqa: E402
from src import generate  # noqa: E402


class DummyServer:
    cold_start_s = None
    url = "http://127.0.0.1:1"

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def fake(monkeypatch):
    calls = []
    monkeypatch.setattr(predict, "LlamaServer", DummyServer)

    def chat(msgs, url=None, lang=None, **kw):
        calls.append(1)
        return "Д: Ученик ошибся в одном из действий." if lang == C.LANG_RU else "Д: Оқушы бір амалда қателескен."
    monkeypatch.setattr(generate, "chat", chat)
    return calls


@pytest.mark.parametrize("fmt,ext", [("csv", "csv"), ("jsonl", "jsonl"), ("jsonl3", "jsonl"), ("jsonl-nested", "jsonl")])
def test_formats_pass_organizer_check(fake, tmp_path, fmt, ext):
    inp = os.path.join(ROOT, "data", "sample_check.csv")
    out = str(tmp_path / f"o.{ext}")
    assert predict.main(["-i", inp, "-o", out, "--format", fmt]) == 0
    from scripts.check_predictions import check
    assert check(inp, out) == []
    if fmt == "jsonl3":
        first = json.loads(open(out, encoding="utf-8").readline())
        assert list(first) == C.OUT_KEYS


def test_resume_from_partial(fake, tmp_path, monkeypatch):
    inp = os.path.join(ROOT, "data", "sample_check.csv")
    out = str(tmp_path / "o.csv")
    monkeypatch.setattr(C, "CHECKPOINT_EVERY", 5)
    real = predict.run_one
    n = {"k": 0}

    def crashing(*a, **k):
        n["k"] += 1
        if n["k"] > 12:
            raise KeyboardInterrupt
        return real(*a, **k)
    monkeypatch.setattr(predict, "run_one", crashing)
    with pytest.raises(KeyboardInterrupt):
        predict.main(["-i", inp, "-o", out])
    part = out + ".partial.jsonl"
    assert os.path.exists(part) and sum(1 for _ in open(part, encoding="utf-8")) == 10
    monkeypatch.setattr(predict, "run_one", real)
    fake.clear()
    assert predict.main(["-i", inp, "-o", out]) == 0
    assert not os.path.exists(part)
    from scripts.check_predictions import check
    assert check(inp, out) == []


def test_foreign_server_on_port_not_used(monkeypatch):
    calls = {}

    def fake_http(method, url, payload=None, timeout=5.0):
        if url.endswith("/props"):
            return 200, {"model_path": "/models/other-model.gguf"}
        return 200, {"status": "ok"}
    monkeypatch.setattr(generate, "_http", fake_http)
    assert generate.serves_model("http://127.0.0.1:8080", "/x/Qwen3.5-0.8B-Q5_K_M.gguf") is False
    monkeypatch.setattr(generate, "_http", lambda *a, **k: (200, {"model_path": "/a/Qwen3.5-0.8B-Q5_K_M.gguf"}))
    assert generate.serves_model("http://127.0.0.1:8080", "/x/Qwen3.5-0.8B-Q5_K_M.gguf") is True


def test_custom_columns_and_output_keys(fake, tmp_path, monkeypatch):
    """Чужие заголовки (--col) и чужие имена ключей/колонок в выходе (--out-key, --out-id, --out-col)."""
    monkeypatch.setattr(C, "COLUMN_OVERRIDES", {})
    monkeypatch.setattr(C, "OUT_KEY_NAMES", {k: k for k in C.OUT_KEYS})
    monkeypatch.setattr(C, "OUT_COL_ID", C.OUT_COL_ID)
    monkeypatch.setattr(C, "OUT_COL_JSON", C.OUT_COL_JSON)
    inp = tmp_path / "in.csv"
    inp.write_text("Q1;Q2;Q3;Q4\nr1;Сколько будет 2 + 3?;6;5\n", encoding="utf-8")
    out = tmp_path / "o.csv"
    rc = predict.main(["-i", str(inp), "-o", str(out), "--col", "id=Q1", "--col", "task=Q2",
                       "--col", "student_answer=Q3", "--col", "correct_answer=Q4",
                       "--out-key", "steps=hints", "--out-id", "item", "--out-col", "answer"])
    assert rc == 0
    import csv
    row = next(csv.DictReader(open(out, encoding="utf-8")))
    assert row["item"] == "r1"
    body = json.loads(row["answer"])
    assert list(body) == ["diagnosis", "hints", "question"] and "5" not in row["answer"]


def test_inspect_data_runs(tmp_path, capsys):
    from scripts import inspect_data
    p = tmp_path / "x.csv"
    p.write_text("№;Условие;Ответ ученика;Правильный ответ;Предмет;Тіл\n1;Является ли 7 простым?;нет;да;алгебра;каз\n"
                 "2;Найдите 2+2;5;;физ-ра;ru\n", encoding="utf-8")
    assert inspect_data.main([str(p)]) == 0
    out = capsys.readouterr().out
    assert "→ task" in out and "Пустой эталон" in out and "yesno" in out and "физ-ра" in out
