import pytest

from src import config as C
from src import forensics as F
from src.normalize import CHOICE, EMPTY, EXPRESSION, FORMULA, NUMBER, TEXT, YESNO, parse_answer


@pytest.mark.parametrize("raw,kind", [
    ("", EMPTY), ("  ", EMPTY), ("-", EMPTY), ("не знаю", EMPTY), ("білмеймін", EMPTY), (None, EMPTY),
    ("42", NUMBER), ("-3,5", NUMBER), ("2,5 т", NUMBER), ("25 000 Н", NUMBER), ("1/2", NUMBER),
    ("x = 5", NUMBER), ("3·10^5 Па", NUMBER), ("1.5e-3", NUMBER), ("50%", NUMBER),
    ("B", CHOICE), ("б)", CHOICE), ("(C)", CHOICE), ("Ответ: Г", CHOICE),
    ("да", YESNO), ("Жоқ", YESNO),
    ("H2SO4", FORMULA), ("NaOH", FORMULA), ("CO₂", FORMULA),
    ("2x + 3", EXPRESSION), ("фотосинтез", TEXT),
])
def test_parse_kinds(raw, kind):
    assert parse_answer(raw).kind == kind


def test_units_si():
    p = parse_answer("2,5 т")
    assert p.dim == "mass" and p.si_value == pytest.approx(2500)
    assert parse_answer("60 км/сағ").dim == "speed"
    assert parse_answer("25 000 Н").value == 25000


@pytest.mark.parametrize("s,c", [
    ("10 Н", "10 Н"), ("10", "10 Н"), ("10,0", "10"), ("2.5", "2,5"), ("1/2", "0,5"),
    ("0.3333", "0.33"), ("1500 г", "1,5 кг"), ("B", "b"), ("Б", "B"), ("H₂O", "H2O"),
    ("Да", "да"), ("x = 2", "2"), ("60 км/сағ", "60 км/сағ"), ("Фотосинтез.", "фотосинтез"),
])
def test_match_correct(s, c):
    card = F.analyze(s, c)
    assert card.student_correct and card.error_type == F.T_CORRECT


@pytest.mark.parametrize("s,c", [
    ("25 Н", "25000 Н"), ("5", "2"), ("11", "1"), ("A", "B"), ("-9", "9"), ("10 м", "10 с"),
    ("1000 байт", "1024 байт"), ("0.3", "0.33"),
])
def test_mismatch(s, c):
    card = F.analyze(s, c)
    assert not card.student_correct and card.error_type != F.T_CORRECT


@pytest.mark.parametrize("s", ["", "   ", "nan", "не знаю", "—"])
def test_empty(s):
    card = F.analyze(s, "42")
    assert card.error_type == F.T_EMPTY and card.confidence == F.ESTABLISHED


@pytest.mark.parametrize("correct", ["2", "25000 Н", "B", "H2SO4", "фотосинтез", "0,5"])
@pytest.mark.parametrize("student", ["", "7", "A", "2"])
def test_card_never_contains_reference(student, correct):
    card = F.analyze(student, correct)
    for lang in (C.LANG_RU, C.LANG_KZ):
        ev = card.evidence_text(lang)
        assert correct not in ev


def test_detector_exception_does_not_crash(monkeypatch):
    def boom(s, c, ctx):
        raise RuntimeError("x")
    monkeypatch.setattr(F, "DETECTORS", [boom] + F.DETECTORS)
    assert F.analyze("1", "1").student_correct


@pytest.mark.parametrize("s,c,subj,t", [
    ("25 Н", "25000 Н", "physics", F.T_UNITS), ("5000 Н", "5 Н", "physics", F.T_UNITS),
    ("1,5 мм", "1,5 м", "physics", F.T_UNITS),
    ("-9", "9", "math", F.T_SIGN), ("5", "4", "cs", F.T_OFF_BY_ONE), ("17 г/моль", "18 г/моль", "chemistry", F.T_OFF_BY_ONE),
    ("2", "-3; 2", "math", F.T_ROOT), ("3", "x = ±3", "math", F.T_ROOT),
    ("H2 + O2 = H2O", "2H2 + O2 = 2H2O", "chemistry", F.T_CHEM_COEF),
    ("A", "B", "chemistry", F.T_CHOICE), ("0.25", "4", "math", F.T_RECIP),
    ("9.7", "9.81", "physics", F.T_ROUND), ("20", "10", "physics", F.T_COEF),
    ("1000 байт", "1024 байт", "cs", F.T_INFO_UNITS), ("5", "2", "math", F.T_UNKNOWN),
])
def test_error_types(s, c, subj, t):
    assert F.analyze(s, c, subject=subj).error_type == t


@pytest.mark.parametrize("s,c", [("25 Н", "25000 Н"), ("-9", "9"), ("0.25", "4"), ("2", "-3; 2"), ("20", "10")])
def test_typed_evidence_has_no_reference(s, c):
    card = F.analyze(s, c)
    import re
    ref_nums = set(re.findall(r"\d+", c))
    for lang in ("RU", "KZ"):
        ev_nums = set(re.findall(r"\d+", card.evidence_text(lang).replace(" ", "")))
        assert not (ref_nums & ev_nums) or card.error_type == F.T_UNITS
