import json

import pytest

from src import config as C
from src.dataio import InputFormatError, detect_lang, map_columns, parse_text, read_records

ROWS = [{"id": "1", "task": "Найдите x: 2x = 4.", "student_answer": "3", "correct_answer": "2",
         "subject": "математика", "language": "ru"},
        {"id": "2", "task": "x-ті табыңыз: 2x = 4.", "student_answer": "", "correct_answer": "2",
         "subject": "математика", "language": "kz"}]


def _csv(delim=",", header=("id", "task", "student_answer", "correct_answer", "subject", "language")):
    lines = [delim.join(header)]
    for r in ROWS:
        lines.append(delim.join(f'"{r[k]}"' for k in ("id", "task", "student_answer", "correct_answer",
                                                       "subject", "language")))
    return "\n".join(lines)


@pytest.mark.parametrize("delim", [",", ";", "\t"])
def test_csv_delimiters(delim):
    recs = parse_text(_csv(delim), "x.csv")
    assert len(recs) == 2 and recs[0][C.COL_TASK].startswith("Найдите") and recs[1][C.COL_CORRECT] == "2"


@pytest.mark.parametrize("enc", ["utf-8", "utf-8-sig", "cp1251"])
def test_encodings(tmp_path, enc):
    p = tmp_path / "in.csv"
    text = _csv(";")
    if enc == "cp1251":
        text = text.replace("x-ті табыңыз", "Найдите x")   # в cp1251 нет казахских букв
    p.write_bytes(text.encode(enc))
    recs = read_records(str(p))
    assert recs[0][C.COL_TASK] == "Найдите x: 2x = 4."


def test_json_list_and_wrapped(tmp_path):
    p = tmp_path / "in.json"
    p.write_text(json.dumps(ROWS, ensure_ascii=False), encoding="utf-8")
    assert len(read_records(str(p))) == 2
    p.write_text(json.dumps({"data": ROWS}, ensure_ascii=False), encoding="utf-8")
    assert len(read_records(str(p))) == 2


def test_jsonl(tmp_path):
    p = tmp_path / "in.jsonl"
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS), encoding="utf-8")
    recs = read_records(str(p))
    assert [r[C.COL_ID] for r in recs] == ["1", "2"]


def test_jsonl_without_extension():
    t = "\n".join(json.dumps(r, ensure_ascii=False) for r in ROWS)
    assert len(parse_text(t, "data.txt")) == 2


@pytest.mark.parametrize("headers", [
    ["ID", "Задача", "Ответ ученика", "Верный ответ", "Предмет", "Язык"],
    ["№", "Есеп", "Оқушы жауабы", "Дұрыс жауап", "Пән", "Тіл"],
    ["id", "problem", "Student Answer", "answer", "Subject", "lang"],
    ["qid", "question", "student_answer", "correct_answer", "discipline", "locale"],
    ["Условие задачи", "Ответ ученика", "Правильный ответ"],
    ["task_text", "student-answer", "reference"],
])
def test_column_synonyms(headers):
    m = map_columns(headers)
    vals = set(m.values())
    assert {C.COL_TASK, C.COL_STUDENT, C.COL_CORRECT} <= vals


def test_student_vs_correct_not_confused():
    m = map_columns(["Ответ", "Ответ ученика", "Задача"])
    assert m["Ответ ученика"] == C.COL_STUDENT and m["Ответ"] == C.COL_CORRECT


def test_missing_columns_clear_error():
    with pytest.raises(InputFormatError) as e:
        map_columns(["foo", "bar", "задача"])
    assert "foo" in str(e.value) and C.COL_STUDENT in str(e.value)


def test_lang_detected_when_missing():
    t = "task,student_answer,correct_answer\nx-ті табыңыз: 2x = 4.,3,2\nНайдите x: 2x = 4.,3,2\n"
    recs = parse_text(t, "a.csv")
    assert recs[0][C.COL_LANG] == C.LANG_KZ and recs[1][C.COL_LANG] == C.LANG_RU
    assert recs[0][C.COL_ID] == "0"


def test_detect_lang():
    assert detect_lang("Гипотенузасын табыңыз") == C.LANG_KZ
    assert detect_lang("Найдите гипотенузу") == C.LANG_RU


def test_numbers_in_json_become_strings():
    recs = parse_text(json.dumps([{"task": "t", "student_answer": 3, "correct_answer": 2.5}]), "a.json")
    assert recs[0][C.COL_STUDENT] == "3" and recs[0][C.COL_CORRECT] == "2.5"


def test_sample_and_redteam_read():
    for p in ("data/sample_check.csv", "data/redteam.csv"):
        recs = read_records(str(C.ROOT / p))
        assert all(r[C.COL_TASK] for r in recs)
