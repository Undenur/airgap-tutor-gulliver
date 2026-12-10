import re

import pytest

from src import config as C
from src import forensics as F
from src import quality as Q
from src import templates as T


# ---------------------------------------------------------------- шаблоны
def _walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk(v, path + (k,))
    else:
        yield path, d


def test_ru_kz_structure_parallel():
    ru, kz = dict(_walk(T.load("RU"))), dict(_walk(T.load("KZ")))
    assert ru.keys() == kz.keys()
    for k in ru:
        assert len(ru[k]) == len(kz[k]), k
        for a, b in zip(ru[k], kz[k]):
            if isinstance(a, list):
                assert len(a) == len(b), k


@pytest.mark.parametrize("lang", ["RU", "KZ"])
def test_templates_no_digits_and_every_type_covered(lang):
    lib = T.load(lang)
    for path, variants in _walk(lib):
        for v in variants:
            text = " ".join(v) if isinstance(v, list) else v
            assert not re.search(r"\d", text), path
    for et in F.ERROR_TYPES + ["yesno"]:
        for f in ("diagnosis", "steps", "question"):
            assert T._variants(lang, "math", et, f), (et, f)


@pytest.mark.parametrize("lang", ["RU", "KZ"])
def test_template_steps_count_and_question_mark(lang):
    for path, variants in _walk(T.load(lang)):
        for v in variants:
            if path[-1] == "steps":
                assert C.MIN_STEPS <= len(v) <= C.MAX_STEPS
            if path[-1] == "question":
                assert v.endswith("?")


def test_pick_deterministic_and_term():
    a = T.pick("RU", "physics", "units", "steps", "id1", "«сила тяжести»")
    assert a == T.pick("RU", "physics", "units", "steps", "id1", "«сила тяжести»")
    no_term = T.pick("RU", "physics", "units", "steps", "id1", None)
    assert all("{term}" not in s and "«»" not in s for s in no_term)


@pytest.mark.parametrize("lang", ["RU", "KZ"])
def test_templates_pass_quality(lang):
    for path, variants in _walk(T.load(lang)):
        for v in variants:
            if "{term}" in str(v):
                v = [x.replace("{term}", "«масса»") for x in v] if isinstance(v, list) else v.replace("{term}", "«масса»")
            if path[-1] == "steps":
                for s in v:
                    assert not Q.field_reasons(s, "step", lang), (path, s, Q.field_reasons(s, "step", lang))
            elif path[-1] == "diagnosis":
                assert not Q.field_reasons(v, "diag", lang), (path, v)
            else:
                rs = [r for r in Q.field_reasons(v, "question", lang) if r != "blacklist"]
                assert not rs, (path, v, rs)


@pytest.mark.parametrize("task,lang,term", [
    ("Масса груза 2,5 т. Найдите силу тяжести, действующую на груз.", "RU", "«сила тяжести»"),
    ("Вычислите молярную массу воды H2O.", "RU", "«молярная масса воды»"),
    ("Тікбұрышты үшбұрыштың катеттері 3 см және 4 см. Гипотенузасын табыңыз.", "KZ", "\"гипотенузасы\""),
    ("Оған әсер ететін ауырлық күшін табыңыз.", "KZ", "\"ауырлық күші\""),
    ("Сколько раз выполнится цикл?", "RU", None),
])
def test_extract_term(task, lang, term):
    assert T.extract_term(task, lang) == term


# ---------------------------------------------------------------- quality
@pytest.mark.parametrize("text,lang,ok", [
    ("Ученик перепутал единицы измерения массы.", "RU", True),
    ("Оқушы масса бірліктерін шатастырған.", "KZ", True),
    ("Ученик перепутал единицы измерения массы.", "KZ", False),
    ("Оқушы масса бірліктерін шатастырған.", "RU", False),
])
def test_lang(text, lang, ok):
    assert ("lang" not in Q.field_reasons(text, "diag", lang)) == ok


def test_kz_with_russian_sentence_fails():
    t = "Оқушы қателескен. Нужно перевести массу в килограммы и проверить."
    assert "lang" in Q.field_reasons(t, "diag", "KZ")


@pytest.mark.parametrize("text,reason", [
    ("Ученик ошибся в вычислениях и", "truncated"), ("Ученик ошибся в вычислениях…", "truncated"),
    ("Д: ученик ошибся в вычислениях.", "format_tag"), ("Ошибка.", "too_short"),
])
def test_diag_reasons(text, reason):
    assert reason in Q.field_reasons(text, "diag", "RU")


def test_question_checks():
    assert "no_qmark" in Q.field_reasons("Какая формула нужна для расчёта", "question", "RU")
    assert "blacklist" in Q.field_reasons("Какое действие нужно выполнить с данными величинами?", "question", "RU")
    assert "blacklist" in Q.field_reasons("Бұл есепке қандай ереже немесе формула керек?", "question", "KZ")
    assert not Q.field_reasons("Почему массу нужно перевести в килограммы?", "question", "RU")


def test_prompt_copy_detected():
    assert "prompt_copy" in Q.field_reasons("Запиши формулу, которая связывает эти величины.", "step", "RU")


def test_nonsense_step():
    assert "nonsense" in Q.field_reasons("Это очень интересная и важная мысль.", "step", "RU", task="Найдите массу.")
    assert not Q.field_reasons("Масса груза дана в тоннах.", "step", "RU", task="Масса груза 2,5 т.")


def test_duplicate_steps_dropped():
    r = Q.check({"diag": "Ученик перепутал единицы массы.",
                 "steps": ["Переведи массу из тонн в килограммы.", "Переведи массу из тонн в килограммы!",
                           "Подставь массу в формулу силы тяжести."],
                 "question": "Почему массу нужно переводить в килограммы?"}, "RU", "Масса 2,5 т.")
    assert len(r.fields["steps"]) == 2 and "duplicate" in r.reasons["steps"]
