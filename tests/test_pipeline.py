"""Сквозной путь с моком generate: модель не нужна."""
import csv
import json
import os

from src import config as C
from src import pipeline
from src.pipeline import predict_one, run_record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def rec(student="5", correct="2", lang="ru", subject="математика", task="Решите 2x + 3 = 7."):
    return {C.COL_ID: "t1", C.COL_TASK: task, C.COL_STUDENT: student, C.COL_CORRECT: correct,
            C.COL_SUBJECT: subject, C.COL_LANG: lang}


def gen_const(text):
    seen = {}

    def g(messages, lang):
        seen["messages"], seen["lang"] = messages, lang
        return text
    g.seen = seen
    return g


def test_reference_never_in_prompt():
    g = gen_const("Д: ok\nШ: a-a-a\nШ: b-b-b\nВ: q?")
    run_record(rec(correct="13579"), g)
    assert "13579" not in json.dumps(g.seen["messages"], ensure_ascii=False)


def test_correct_student_answer_not_in_prompt_nor_output():
    g = gen_const("")
    tr = run_record(rec(student="24680", correct="24680"), g)
    assert "24680" not in json.dumps(tr.messages, ensure_ascii=False)
    assert "24680" not in json.dumps(tr.final, ensure_ascii=False)
    assert tr.skipped_generation and "messages" not in g.seen   # режим «верно» — шаблоны, без модели


def test_leak_removed_end_to_end():
    g = gen_const("Д: Ошибка. Правильный ответ 2.\nШ: Вычти 3.\nШ: Получишь x = 2.\nВ: Чему равен x, если 2x = 4?")
    out = predict_one(rec(), g)
    s = json.dumps(out, ensure_ascii=False)
    import re
    assert not re.search(r"(?<![\dA-Za-zА-Яа-я^])2(?![\dA-Za-zА-Яа-я])", s.replace("2x", ""))
    assert list(out) == C.OUT_KEYS


def test_generate_exception_gives_fallback():
    def boom(m, lang):
        raise ConnectionError("server down")
    tr = run_record(rec(lang="kz"), boom)
    assert tr.error and tr.full_fallback and tr.lang == C.LANG_KZ
    assert C.MIN_STEPS <= len(tr.final[C.OUT_STEPS]) <= C.MAX_STEPS


def test_predict_one_never_raises(monkeypatch):
    monkeypatch.setattr(pipeline, "run_record", lambda *a, **k: 1 / 0)
    out = predict_one(rec(), gen_const(""))
    assert list(out) == C.OUT_KEYS


def test_language_routed_to_prompt():
    g = gen_const("")
    run_record(rec(lang="қаз"), g)
    assert g.seen["lang"] == C.LANG_KZ and "репетиторсың" in g.seen["messages"][0]["content"]


def test_static_prefix_identical_across_records():
    g1, g2 = gen_const(""), gen_const("")
    run_record(rec(task="A", student="1"), g1)
    run_record(rec(task="B", student="", subject="физика"), g2)
    assert g1.seen["messages"][0] == g2.seen["messages"][0]


def test_sample_csv_runs_with_mock(tmp_path):
    from eval.run_eval import mock_gen
    path = os.path.join(ROOT, "data", "sample_check.csv")
    with open(path, encoding=C.CSV_ENCODING) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 16
    langs = {pipeline.map_lang(r[C.COL_LANG]) for r in rows}
    subjects = {pipeline.map_subject(r[C.COL_SUBJECT]) for r in rows}
    assert langs == {C.LANG_RU, C.LANG_KZ} and len(subjects) == 4
    for r in rows:
        tr = run_record(r, mock_gen)
        assert not tr.leak_after and not tr.error


def test_predict_cli_writes_csv_and_jsonl(tmp_path, monkeypatch):
    import predict
    from eval.run_eval import mock_gen

    class FakeServer:
        def __init__(self, *a, **k):
            self.cold_start_s, self.url = 0.0, "http://x"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(predict, "LlamaServer", FakeServer)
    from src import generate
    monkeypatch.setattr(generate, "chat", lambda msgs, url=None, lang=None: mock_gen(msgs, lang))
    src = os.path.join(ROOT, "data", "sample_check.csv")
    out_csv, out_jsonl = tmp_path / "o.csv", tmp_path / "o.jsonl"
    assert predict.main(["-i", src, "-o", str(out_csv)]) == 0
    assert predict.main(["-i", src, "-o", str(out_jsonl)]) == 0
    with open(out_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and list(json.loads(rows[0][C.OUT_COL_JSON])) == C.OUT_KEYS
    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20 and json.loads(lines[0])[C.OUT_COL_ID] == "ru01"


def test_processing_order_groups_languages_and_output_order_kept():
    rows = [rec(lang=l) for l in ["kz", "ru", "kz", "ru"]]
    order = pipeline.processing_order(rows)
    langs = [pipeline.map_lang(rows[i][C.COL_LANG]) for i in order]
    assert langs == sorted(langs) and sorted(order) == [0, 1, 2, 3]


def test_correct_answer_diag_is_deterministic():
    g = gen_const("Д: Ученик ошибся в формуле.\nШ: проверь формулу\nШ: проверь единицы\nВ: Что проверить?")
    out = predict_one(rec(student="2", correct="2"), g)
    assert "верн" in out[C.OUT_DIAGNOSIS].lower()


def test_system_prompt_echo_removed():
    g = gen_const("Д: Ученик сложил.\nШ: Правила: не называй правильный ответ, не доводи вычисления до итогового числа, "
                  "не пересказывай условие.\nШ: Найди дано.\nШ: Запиши закон сохранения.\nВ: Что дано в задаче?")
    tr = run_record(rec(), g)
    assert all("не называй" not in s for s in tr.final[C.OUT_STEPS]) and "prompt_copy" in tr.quality["steps"]
