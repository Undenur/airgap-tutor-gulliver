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
            text = T._SLOT_RE.sub("", " ".join(v) if isinstance(v, list) else v)
            assert not re.search(r"\d", text), path
            assert not re.search(r"(?<!\w)(?:в\s+\w+\s+раз|есе\b|больше\s+(?:твоего|верного)|на единицу|бірге\s+өзгеше)", text), path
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


SAMPLE_SLOTS = {
    "RU": {"goal": "«сила тяжести»", "d1": "«2,5 т»", "d2": "«g = 10 Н/кг»", "feature": "«щёлочь»",
           "f1": "«H2O»", "code": "«for i in range(5)»"},
    "KZ": {"goal": "\"ауырлық күші\"", "d1": "\"2,5 т\"", "d2": "\"g = 10 Н/кг\"", "feature": "\"сілті\"",
           "f1": "\"H2O\"", "code": "\"for i in range(5)\""},
}
PREFIX = {"RU": "Ответ неверный: ", "KZ": "Жауап қате: "}


def test_slotted_variant_preferred_and_fallback():
    s = {"d1": "«2,5 т»", "goal": "«сила тяжести»"}
    info = {}
    q = T.pick("RU", "physics", "units", "question", "k1", slots=s, info=info)
    assert info["slotted"] and "«2,5 т»" in q
    q2 = T.pick("RU", "physics", "units", "question", "k1", slots={}, info=info)
    assert not info["slotted"] and "{" not in q2 and "«" not in q2


def test_topic_scope_only_when_topic():
    st = T.pick("RU", "chemistry", "unknown", "steps", "k", slots={"f1": "«H2O»"}, topics={"molar"})
    assert any("атом" in x for x in st)
    st2 = T.pick("RU", "chemistry", "unknown", "steps", "k", slots={}, topics=set())
    assert not any("атомные массы" in x for x in st2)


def test_pick_deterministic_and_term():
    a = T.pick("RU", "physics", "units", "steps", "id1", "«сила тяжести»")
    assert a == T.pick("RU", "physics", "units", "steps", "id1", "«сила тяжести»")
    no_term = T.pick("RU", "physics", "units", "steps", "id1", None)
    assert all("{term}" not in s and "«»" not in s for s in no_term)


@pytest.mark.parametrize("lang", ["RU", "KZ"])
def test_templates_pass_quality(lang):
    for path, variants in _walk(T.load(lang)):
        for v in variants:
            fill = SAMPLE_SLOTS[lang]
            v = [T._fill(x, fill) for x in v] if isinstance(v, list) else T._fill(v, fill)
            if path[-1] == "diagnosis" and path[1] not in ("correct", "empty"):
                v = PREFIX[lang] + v[0].lower() + v[1:]
            mode = "correct" if "correct" in path else "wrong"
            if path[-1] == "steps":
                for s in v:
                    assert not Q.field_reasons(s, "step", lang, mode=mode), (path, s)
            elif path[-1] == "diagnosis":
                assert not Q.field_reasons(v, "diag", lang, mode=mode), (path, v)
            else:
                rs = [r for r in Q.field_reasons(v, "question", lang, mode=mode) if r != "blacklist"]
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
    assert "prompt_copy" in Q.field_reasons("Перечисли значения i, которые реально получит цикл.", "step", "RU")
    assert "prompt_copy" in Q.field_reasons("Нельзя называть правильный ответ и вычислять его.", "step", "RU")


def test_nonsense_step():
    assert "nonsense" in Q.field_reasons("Это очень интересная и важная мысль.", "step", "RU", task="Найдите массу.")
    assert not Q.field_reasons("Масса груза дана в тоннах.", "step", "RU", task="Масса груза 2,5 т.")


def test_duplicate_steps_dropped():
    r = Q.check({"diag": "Ученик перепутал единицы массы.",
                 "steps": ["Переведи массу из тонн в килограммы.", "Переведи массу из тонн в килограммы!",
                           "Подставь массу в формулу силы тяжести."],
                 "question": "Почему массу нужно переводить в килограммы?"}, "RU", "Масса 2,5 т.")
    assert len(r.fields["steps"]) == 2 and "duplicate" in r.reasons["steps"]


@pytest.mark.parametrize("text,key,lang,reason", [
    ("Оқушының жауабы дұрыс, бірақ (сенімділік: анықталды) қайталау керек?", "question", "KZ", "format_tag"),
    ("Таңбасы қарама-қарсы болғандықтан, -9 дұрыс.", "step", "KZ", "claims_correct"),
    ("Ответ ученика верный, но без единиц.", "diag", "RU", "claims_correct"),
    ("Дұрыс жауап: жүз он деп жаз?", "question", "KZ", "spoiler_phrase"),
    ("Правильный ответ получается умножением.", "diag", "RU", "spoiler_phrase"),
    ("Қай зат қышқылға жатады?", "diag", "KZ", "is_question"),
    ("Оқушы дұрыс жауапты айту, оны есептеу керек деп ойлаған.", "diag", "KZ", "prompt_copy"),
    ("Какое действие нужно выполнить с полученным числом?", "question", "RU", "blacklist"),
])
def test_block2_quality_reasons(text, key, lang, reason):
    assert reason in Q.field_reasons(text, key, lang)


def test_task_copy():
    task = "Тікбұрышты үшбұрыштың катеттері 3 см және 4 см. Гипотенузасын табыңыз."
    assert "task_copy" in Q.field_reasons("Тікбұрышты үшбұрыштың катеттері 3 см және 4 см.", "step", "KZ", task)


def test_not_correct_is_not_claim():
    assert "claims_correct" not in Q.field_reasons("Ответ ученика неверный: ошибка в знаке.", "diag", "RU")
    assert "claims_correct" not in Q.field_reasons("Оқушының жауабы дұрыс емес: таңбада қате бар.", "diag", "KZ")


@pytest.mark.parametrize("text,lang", [
    ("25 Н — это правильное значение.", "RU"), ("Ученик выбрал правильный вариант ответа.", "RU"),
    ("Оқушы дұрыс нұсқаны таңдаған.", "KZ"),
])
def test_claims_correct_extended(text, lang):
    assert "claims_correct" in Q.field_reasons(text, "diag", lang)


def test_example_copy_detected():
    assert "prompt_copy" in Q.field_reasons("Оқушы ауданды тапқан: есептеушілік қабілеттілік ескеру керек.", "diag", "KZ")
