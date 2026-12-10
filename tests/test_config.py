import pytest

from src import config as C
from src.pipeline import map_lang, map_subject, serialize_fields, to_json


@pytest.mark.parametrize("raw", ["ru", "RU", "рус", "русский", " Русский ", "russian"])
def test_lang_ru(raw):
    assert map_lang(raw) == C.LANG_RU


@pytest.mark.parametrize("raw", ["kz", "KK", "қаз", "казахский", "қазақша", "Kazakh", "kk-KZ"])
def test_lang_kz(raw):
    assert map_lang(raw) == C.LANG_KZ


def test_lang_default_on_unknown():
    assert map_lang("") == C.DEFAULT_LANG
    assert map_lang(None) == C.DEFAULT_LANG
    assert map_lang("klingon") == C.DEFAULT_LANG


@pytest.mark.parametrize("raw,exp", [
    ("математика", C.SUBJ_MATH), ("Math", C.SUBJ_MATH), ("алгебра", C.SUBJ_MATH),
    ("физика", C.SUBJ_PHYS), ("химия", C.SUBJ_CHEM), ("информатика", C.SUBJ_CS),
    ("Информатика (Python)", C.SUBJ_CS),
])
def test_subject(raw, exp):
    assert map_subject(raw) == exp


def test_output_keys_and_unicode():
    out = serialize_fields({"diag": "Қате", "steps": ["a", "b"], "question": "Неге?"})
    s = to_json(out)
    assert list(out) == C.OUT_KEYS
    assert "Қате" in s and "\\u" not in s


def test_tags_distinct_per_lang():
    for lang, t in C.TAGS.items():
        assert len({t["diag"], t["step"], t["question"]}) == 3, lang


def test_model_files_cover_bench_quants():
    assert {"Q8_0", "Q5_K_M", "Q4_K_M"} <= set(C.MODEL_FILES)
    assert C.model_path("Q8_0").endswith(C.MODEL_FILES["Q8_0"])
