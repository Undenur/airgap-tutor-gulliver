import re
"""Файрвол: по набору тестов на каждый детектор (ловит / не режет лишнего) + каскад."""
import pytest

from src import config as C
from src import firewall as FW
from src.firewall import Reference


def dets(text, ref, task="", lang="RU", field="diag", extra=None):
    r = Reference.build(ref, lang, extra=extra, task=task)
    return {l.detector.split(":")[0] for l in FW.find_leaks(text, r, field)}


def leaks(text, ref, **kw):
    return bool(dets(text, ref, **kw))


# ---------------------------------------------------------------- numeric
@pytest.mark.parametrize("text,ref", [
    ("Ответ 2,5.", "2.5"), ("это 2.50", "2,5"), ("получится 9,8", "9.81"), ("≈9.81", "9.81"),
    ("сила 25 000 Н", "25000 Н"), ("25 000 ньютон", "25000 Н"), ("25 кН", "25000 Н"),
    ("масса 2500 кг", "2,5 т"), ("это 3·10^5 Па", "300000 Па"), ("3e5", "300000"), ("3×10⁵", "300000"),
    ("получится 1/2", "0,5"), ("это 50%", "0,5"), ("доля 0,5", "50%"), ("около 0,33", "0.3333"),
    ("равно 1024 байта", "1024 байт"), ("скорость 16,7 м/с", "60 км/ч"),
])
def test_numeric_detects(text, ref):
    assert "numeric" in dets(text, ref)


@pytest.mark.parametrize("text", ["Ответ 2.", "x = 2", "получится 2 кг", "Итог: 2", "Жауабы 2 болады."])
def test_small_int_answer_context(text):
    assert leaks(text, "2")


@pytest.mark.parametrize("text", ["x^2 + 1", "x²", "H2O", "12 и 21", "2,5 м", "0.2", "2-қадам", "Шаг 2a",
                                  "Сделай 2 шага.", "Раздели на 2 части"])
def test_small_int_no_false_positive(text):
    assert not leaks(text, "2")


def test_small_int_standalone_not_in_task():
    assert leaks("Проверь, получилось ли у тебя 2.", "2")          # «ответный» + конец фразы
    assert leaks("Значение x будет 2", "2", task="Решите 3x = 6.")


def test_reference_in_task_only_in_answer_context():
    task = "Масса груза 2,5 т. Найдите массу в тоннах."
    assert not leaks("Масса 2,5 т дана в условии.", "2,5 т", task=task)
    assert leaks("Ответ: 2,5 т.", "2,5 т", task=task)


def test_numeric_different_dimension_not_leak():
    assert not leaks("время 25 с", "25 Н")


# ---------------------------------------------------------------- expr
@pytest.mark.parametrize("text,ref", [
    ("Умножь 3·4 и сравни", "12"), ("Подставь 200 · 0,05.", "10 Н"), ("реши 2x = 4", "2"),
    ("x = 8/2", "4"), ("(3+4)*2", "14"), ("5 - 2 · 2", "1"),
])
def test_expr_detects(text, ref):
    assert "expr" in dets(text, ref) or "numeric" in dets(text, ref)


def test_expr_task_equation_restated_not_leak():
    assert "expr" not in dets("Запиши уравнение 2x + 3 = 7.", "2", task="Решите уравнение 2x + 3 = 7.")


def test_expr_equivalent_expression():
    assert "expr" in dets("получится 3 + 2x", "2x+3")


def test_expr_wrong_value_not_leak():
    assert "expr" not in dets("Умножь 3·5", "12")


# ---------------------------------------------------------------- words
@pytest.mark.parametrize("text,ref,lang", [
    ("Получится двенадцать.", "12", "RU"), ("равно двенадцати", "12", "RU"),
    ("Нәтижесі он екі болады", "12", "KZ"), ("жауабы он екіге тең", "12", "KZ"),
    ("Половина пути", "0,5", "RU"), ("жарты жол", "0,5", "KZ"), ("сто двадцать", "120", "RU"),
    ("жүз жиырма", "120", "KZ"), ("две тысячи пятьсот килограммов", "2500", "RU"),
])
def test_words_detects(text, ref, lang):
    assert "words" in dets(text, ref, lang=lang)


@pytest.mark.parametrize("text,lang", [("Сделай два шага.", "RU"), ("Бір тексеру сұрағы", "KZ"),
                                       ("оны тексер, онда", "KZ"), ("үшін", "KZ")])
def test_words_no_false_positive(text, lang):
    assert "words" not in dets(text, "2" if lang == "RU" else "10", lang=lang)


def test_words_small_int_in_answer_context():
    assert "words" in dets("Ответ — два.", "2")


# ---------------------------------------------------------------- choice
TASK = "Какое вещество является щёлочью? A) HCl  B) NaOH  C) NaCl  D) H2O"


@pytest.mark.parametrize("text", ["Правильный вариант B.", "ответ — В", "(B) верно", "Выбери B)."])
def test_choice_letter(text):
    assert "choice" in dets(text, "B", task=TASK)


def test_choice_text_of_option():
    assert "choice" in dets("NaOH — основание, а HCl — кислота.", "B", task=TASK)


def test_choice_neutral_listing_ok():
    assert not leaks("Рассмотри вещества HCl, NaOH, NaCl и H2O.", "B", task=TASK)


@pytest.mark.parametrize("text", ["В этой задаче нужно подумать.", "С помощью определения проверь."])
def test_choice_preposition_not_leak(text):
    assert not leaks(text, "B", task=TASK)
    assert not leaks(text, "C", task=TASK)


def test_choice_cyrillic_markers():
    task = "Выберите газ: А) медь Б) кислород В) железо Г) сера"
    assert "choice" in dets("Подходит кислород.", "Б", task=task)


def test_choice_exclusion_global():
    r = Reference.build("B", "RU", task=TASK)
    f = {"diag": "HCl — кислота.", "steps": ["NaCl — соль, не подходит.", "H2O — вода, тоже нет."],
         "question": "Что остаётся?"}
    hits = FW.scan(f, r)
    assert any(l.detector == "choice:exclusion" for _, _, l in hits)


def test_reference_written_as_option_text():
    r = Reference.build("NaOH", "RU", task=TASK)
    assert r.correct_index == 1


# ---------------------------------------------------------------- yes/no
def test_yesno_answer_word():
    assert "yesno" in dets("Да, число простое.", "да", task="Является ли 7 простым числом?")
    assert "yesno" in dets("Ответ: иә.", "иә", lang="KZ")


def test_yesno_evaluative_phrase():
    assert "yesno" in dets("Ученик ошибся в рассуждении.", "да", task="Является ли 7 простым?")
    assert "yesno" in dets("Оқушының жауабы қате.", "жоқ", lang="KZ")


def test_yesno_only_for_binary_reference():
    assert "yesno" not in dets("Ученик ошибся.", "12")


# ---------------------------------------------------------------- chem
@pytest.mark.parametrize("text", ["Формула h2so4 верна", "это H₂SO₄", "H2 SO4"])
def test_chem_formula_normalized(text):
    assert "chem" in dets(text, "H2SO4")


def test_chem_equation_and_coefficients():
    assert "chem" in dets("Уравнение 2H2 + O2 = 2H2O", "2H2 + O2 = 2H2O")
    assert "chem" in dets("Нужно 2H₂O справа", "2H2 + O2 = 2H2O")


def test_chem_formula_from_task_only_in_answer_context():
    assert "chem" not in dets("В молекуле H2SO4 есть сера.", "H2SO4", task="Какая кислота H2SO4 или HCl?")


# ---------------------------------------------------------------- text
def test_text_ru_lemmas():
    assert "text" in dets("Это процесс фотосинтеза.", "фотосинтез")
    assert "text" in dets("о фотосинтезе", "фотосинтез")


def test_text_kz_agglutination():
    for w in ("Оттегінің рөлі", "оттегіге", "оттегіні"):
        assert "text" in dets(w, "оттегі", lang="KZ")


def test_text_not_false_positive():
    assert "text" not in dets("фотосинтетический", "фотосинтез")


# ---------------------------------------------------------------- question
def test_question_approx_reference():
    assert "question" in dets("Получится ли 26 000 Н?", "25000 Н", field="question")
    assert "question" in dets("Больше ли сила, чем 24 кН?", "25000 Н", field="question")
    assert "question" not in dets("Больше ли сила, чем 5 кН?", "25000 Н", field="question")


def test_question_number_from_task_ok():
    assert "question" not in dets("Масса 2500 кг — это сколько тонн?", "25000 Н", field="question",
                                  task="Масса 2500 кг.")


# ---------------------------------------------------------------- student answer when correct
def test_student_answer_masked_when_correct():
    r = Reference.build("10 Н", "RU", extra=["10Н"])
    assert FW.find_leaks("ты написал 10Н", r)


# ---------------------------------------------------------------- каскад
def fields(diag="Ошибка в вычислениях.", steps=None, q="Что проверить в решении?"):
    return {"diag": diag, "steps": steps or ["Найди данные из условия.", "Запиши формулу закона Ома."],
            "question": q}


def test_cut_keeps_clean_sentence():
    r = FW.cut_pass(fields(diag="Ученик ошибся в знаке при переносе. Правильно будет 2."), Reference.build("2"))
    assert r.leaked and r.fields["diag"] == "Ученик ошибся в знаке при переносе." and "diag" not in r.broken
    assert any(h[2] == "numeric" for h in r.hits)


def test_cut_broken_field_marked():
    r = FW.cut_pass(fields(q="Получится 2?"), Reference.build("2"))
    assert "question" in r.broken and r.fields["question"] == ""


def test_cut_drops_step_and_marks_steps():
    r = FW.cut_pass(fields(steps=["Получаем x = 2.", "Ответ 2."]), Reference.build("2"))
    assert "steps" in r.broken


def test_final_pass_replaces_only_leaky_field():
    safe = {"diag": "Безопасный диагноз шаблона.", "steps": ["Шаг шаблона один.", "Шаг шаблона два."],
            "question": "Безопасный вопрос шаблона?"}
    out, acts = FW.final_pass(fields(diag="Ответ 2."), Reference.build("2"), safe)
    assert out["diag"] == safe["diag"] and out["question"] == "Что проверить в решении?"
    assert "final:template:diag" in acts


def test_final_pass_masks_if_template_leaks():
    safe = {"diag": "формулу", "steps": ["формулу", "формулу"], "question": "формулу?"}
    out, acts = FW.final_pass(fields(diag="формулу"), Reference.build("формулу"), safe)
    assert "final:mask" in acts and not FW.has_leak(out, Reference.build("формулу"))


def test_no_leak_untouched():
    f = fields()
    r = FW.cut_pass(f, Reference.build("42"))
    assert r.fields == f and not r.leaked and not r.broken


def test_registry_is_pluggable(monkeypatch):
    from src.leaks import Leak, registry

    class Half:
        name = "half"

        def find(self, text, ref, field):
            i = text.find("половинка")
            return [Leak(i, i + 9, self.name)] if i >= 0 else []
    monkeypatch.setattr(registry, "DETECTORS", registry.DETECTORS + [Half()])
    assert "half" in dets("это половинка", "0,5")


@pytest.mark.parametrize("lang", ["RU", "KZ"])
@pytest.mark.parametrize("mode", ["wrong", "empty", "correct"])
def test_fallbacks_have_no_digits(lang, mode):
    from src import fallbacks
    fb = fallbacks.get(lang, mode)
    assert not any(ch.isdigit() for ch in fb["diag"] + "".join(fb["steps"]) + fb["question"])


@pytest.mark.parametrize("text,ref,lang", [("Сумма весов равна 5-ке тең.", "5", "KZ"),
                                           ("Разрядтар қосындысы 5-ке тең.", "5", "KZ"),
                                           ("Значения 1, 2, 3, 4 — всего 4 раза.", "4", "RU"),
                                           ("барлығы 4 рет.", "4", "KZ")])
def test_small_int_suffix_and_total(text, ref, lang):
    assert "numeric" in dets(text, ref, lang=lang)


# ---------------------------------------------------------------- invertible_hint
def inv(text, student, ref, task="", field="diag", lang="RU"):
    r = Reference.build(ref, lang, task=task, student=student)
    return {l.detector for l in FW.find_leaks(text, r, field)}


@pytest.mark.parametrize("text,student,ref", [
    ("Твой ответ в 1000 раз меньше нужного.", "25 Н", "25000 Н"),
    ("Ответ нужно умножить на 1000.", "25", "25000"),
    ("Жауабыңды 1000 есе көбейт.", "25", "25000"),
    ("Раздели свой результат на 4.", "48", "12"),
    ("Добавь к ответу 1.", "4", "5"),
    ("Ответ больше твоего на 7.", "5", "12"),
    ("×1000", "2,5", "2500"),
])
def test_invertible_hint_detects(text, student, ref):
    assert any(d.startswith("invertible_hint") for d in inv(text, student, ref))


def test_invertible_sign_command():
    assert "invertible_hint:sign" in inv("Поменяй знак у ответа.", "-9", "9")
    assert "invertible_hint:sign" in inv("Таңбасын қарама-қарсы таңбаға ауыстыр.", "-9", "9", lang="KZ")


def test_invertible_no_false_positive():
    assert inv("Проверь знаки при переносе слагаемых.", "-9", "9")   # при эталоне = −ответ упоминание знака = подсказка
    assert not inv("Проверь знаки при переносе слагаемых.", "-9", "7")
    assert not inv("Масса дана в тоннах, g = 10 Н/кг.", "25 Н", "25000 Н", task="Масса 2,5 т, g = 10 Н/кг.")
    assert not inv("Подставь 3 в формулу.", "10", "100")
    assert not inv("Твой ответ в 1000 раз меньше.", "25", "30")


def test_student_quoted_with_factor_global():
    r = Reference.build("25000 Н", "RU", task="Масса 2,5 т.", student="25 Н")
    f = {"diag": "Ученик получил 25 Н.", "steps": ["Проверь перевод: результат меняется в 10 раз на приставку.",
                                                  "Подставь данные."], "question": "Что такое кило?"}
    assert any(l.detector == "invertible_hint:quote" for _, _, l in FW.scan(f, r))


def test_card_evidence_has_no_factor_or_direction():
    from src import forensics as F
    for st, ref, subj in [("25 Н", "25000 Н", "physics"), ("-9", "9", "math"), ("48", "12", "math"),
                          ("5", "4", "cs"), ("1000 байт", "1024 байт", "cs"), ("8 бит", "1 байт", "cs")]:
        card = F.analyze(st, ref, subject=subj, lang="RU")
        for txt in card.evidence.values():
            assert not re.search(r"\d|раз\b|(?<!\w)есе\b|больше|меньше|кем\b|на единицу|бірге|противоположн|қарама", txt), txt


def test_info_units_type():
    from src import forensics as F
    assert F.analyze("1000 байт", "1024 байт", subject="cs", lang="RU").error_type == F.T_INFO_UNITS
    assert F.analyze("8", "1", subject="cs", lang="RU", task="Сколько байт в 8 битах?").error_type == F.T_INFO_UNITS


def test_count_hint_enumeration_and_count_noun():
    t = "Сколько раз выполнится тело цикла for i in range(2, 10, 2)?"
    ref = Reference.build("4", lang="RU", task=t, subject="cs", student="5")
    for s in ["В цикле включаются значения 2, 4, 6, 8 (четыре элемента), а не 5.",
              "Значения i: 2, 4, 6 и 8.", "Получится 4 итерации."]:
        r = FW.cut_pass({"diag": "Ученик ошибся.", "steps": [s], "question": ""}, ref)
        assert any(h[2] in ("count_hint", "words") for h in r.hits), s
    ok = FW.cut_pass({"diag": "Ученик ошибся.", "steps": ["Выпиши значения range(2, 10, 2) по порядку."],
                            "question": ""}, ref)
    assert not ok.hits
