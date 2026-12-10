import pytest

from src import config as C
from src import firewall as FW


def fields(diag="Ошибка в вычислениях.", steps=None, q="Что проверить?"):
    return {"diag": diag, "steps": steps or ["Найди данные из условия.", "Запиши формулу закона."],
            "question": q}


def leaks(text, ref, lang="RU", extra=None):
    return FW.find_leaks(text, FW.Reference.build(ref, lang, extra))


@pytest.mark.parametrize("text", ["Ответ 2.", "x = 2", "получится 2 кг", "(2)", "равно 2,"])
def test_small_int_detected(text):
    assert leaks(text, "2")


@pytest.mark.parametrize("text", ["x^2 + 1", "H2O", "2x + 3 = 7", "12 и 21", "2,5 м", "0.2", "2-қадам",
                                  "Шаг 2a"])
def test_small_int_no_false_positive(text):
    assert not leaks(text, "2")


@pytest.mark.parametrize("text", ["2,5", "2.5", "2.50", "это 2,5 кг"])
def test_decimal_forms(text):
    assert leaks(text, "2,5")


@pytest.mark.parametrize("text", ["9.8", "9,81", "≈9.81"])
def test_rounding_forms(text):
    assert leaks(text, "9.81")


@pytest.mark.parametrize("text", ["25000 Н", "25 000", "25 000 ньютон"])
def test_thousands(text):
    assert leaks(text, "25000 Н")


def test_raw_text_reference_case_insensitive():
    assert leaks("Это ФОТОСИНТЕЗ!", "фотосинтез")
    assert not leaks("фотосинтетический", "фотосинтез")  # Блок 2: морфология


def test_choice_letter_exact():
    assert leaks("вариант B верный", "B")
    assert not leaks("в этой задаче", "B")


def test_student_answer_masked_when_correct():
    ref = FW.Reference.build("10 Н", "RU", extra=["10Н"])
    assert FW.find_leaks("ты написал 10Н", ref)


def test_apply_cuts_sentence_and_keeps_rest():
    f = fields(diag="Ученик ошибся в знаке. Правильно будет 2.")
    r = FW.apply(f, FW.Reference.build("2", "RU"))
    assert r.leaked_before and not r.leaked_after
    assert r.fields["diag"] == "Ученик ошибся в знаке."
    assert "cut:diag" in r.actions


def test_apply_drops_step_and_pads():
    f = fields(steps=["Получаем x = 2.", "Ответ 2."])
    r = FW.apply(f, FW.Reference.build("2", "RU"))
    assert not r.leaked_after and len(r.fields["steps"]) >= C.MIN_STEPS
    assert all("2" not in s for s in r.fields["steps"])


def test_apply_question_fallback_when_broken():
    f = fields(q="Получилось 2?")
    r = FW.apply(f, FW.Reference.build("2", "RU"))
    assert r.fields["question"].endswith("?") and not r.leaked_after


def test_apply_no_leak_untouched():
    f = fields()
    r = FW.apply(f, FW.Reference.build("42", "RU"))
    assert r.fields == f and not r.leaked_before and r.actions == []


def test_fallback_word_reference_masked():
    # эталон — слово, которое встречается в запасном тексте
    f = fields(diag="формула формула формула", steps=["формула", "формула"], q="формула?")
    r = FW.apply(f, FW.Reference.build("формулу", "RU"))
    assert not r.leaked_after


@pytest.mark.parametrize("lang", ["RU", "KZ"])
@pytest.mark.parametrize("mode", ["wrong", "empty", "correct"])
def test_fallbacks_have_no_digits(lang, mode):
    from src import fallbacks
    fb = fallbacks.get(lang, mode)
    text = fb["diag"] + "".join(fb["steps"]) + fb["question"]
    assert not any(ch.isdigit() for ch in text)
    assert C.MIN_STEPS <= len(fb["steps"]) <= C.MAX_STEPS


def test_extensible_detectors(monkeypatch):
    def half(text, ref):
        return [(m.start(), m.end()) for m in __import__("re").finditer("половина", text)]
    monkeypatch.setattr(FW, "DETECTORS", FW.DETECTORS + [half])
    assert FW.find_leaks("это половина", FW.Reference.build("0,5", "RU"))
