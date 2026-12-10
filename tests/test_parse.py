from src import config as C
from src.parse import parse_output


def test_clean_ru():
    r = parse_output("Д: Ошибка в знаке.\nШ: Перенеси число.\nШ: Раздели.\nВ: Что делать дальше?", "RU")
    assert r.diag == "Ошибка в знаке."
    assert r.steps == ["Перенеси число.", "Раздели."]
    assert r.question == "Что делать дальше?"
    assert not r.used_fallback


def test_clean_kz_tags():
    r = parse_output("Д: Таңба қате.\nҚ: Санды көшір.\nҚ: Бөл.\nС: Әрі қарай не істейміз?", "KZ")
    assert len(r.steps) == 2 and r.question.endswith("?") and not r.used_fallback


def test_mixed_tags_and_markdown():
    txt = "**Д:** ошибка\n1. Ш: первый\n- Ш 2: второй\n**В:** вопрос"
    r = parse_output(txt, "RU")
    assert r.diag.startswith("ошибка")
    assert [s.rstrip(".") for s in r.steps] == ["первый", "второй"]
    assert r.question == "вопрос?"


def test_template_echo_removed():
    txt = ("Д: в чём ошибка ученика (одно предложение) — ученик сложил.\n"
           "Ш: Шаг 1: найди дано\nШ: второй шаг — подставь\nВ: Проверочный вопрос: Почему так?")
    r = parse_output(txt, "RU")
    assert r.diag == "ученик сложил."
    assert r.steps[0].startswith("найди") and r.steps[1].startswith("подставь")
    assert r.question == "Почему так?"


def test_steps_padded_to_min():
    r = parse_output("Д: ошибка\nШ: только один шаг\nВ: вопрос?", "RU")
    assert len(r.steps) == C.MIN_STEPS and "steps" in r.used_fallback


def test_steps_truncated_to_max():
    txt = "Д: x\n" + "".join(f"Ш: шаг номер {i}\n" for i in range(7)) + "В: ну?"
    r = parse_output(txt, "RU")
    assert len(r.steps) == C.MAX_STEPS


def test_think_residue_stripped():
    r = parse_output("<think>считаю... ответ 42</think>\nД: ошибка\nШ: а-а-а\nШ: б-б-б\nВ: в?", "RU")
    assert r.thinking_residue and "42" not in r.diag + "".join(r.steps) + r.question


def test_unclosed_think():
    r = parse_output("<think>бесконечные рассуждения", "RU")
    assert r.thinking_residue and r.full_fallback


def test_garbage_gives_fallback_in_lang():
    r = parse_output("lorem ipsum %%%", "KZ")
    assert r.full_fallback and "қате" in r.diag.lower()
    assert len(r.steps) >= C.MIN_STEPS and r.question.endswith("?")


def test_empty_output():
    r = parse_output("", "RU")
    assert r.full_fallback and r.question.endswith("?")


def test_truncated_question():
    r = parse_output("Д: ошибка\nШ: раз-раз\nШ: два-два\nВ: Сколько будет", "RU")
    assert r.question == "Сколько будет?"


def test_second_answer_cut_off():
    txt = "Д: первая\nШ: s1-s1\nШ: s2-s2\nВ: вопрос один?\n\nД: вторая\nШ: s3-s3\nВ: q2?"
    r = parse_output(txt, "RU")
    assert r.diag == "первая." and r.question == "вопрос один?" and len(r.steps) == 2


def test_multiline_continuation():
    r = parse_output("Д: ошибка\nв знаке\nШ: раз\nи ещё\nШ: два-два\nВ: вопрос?\nхвост", "RU")
    assert r.diag == "ошибка в знаке." and r.steps[0] == "раз и ещё." and r.question == "вопрос?"


def test_intro_before_tags_ignored():
    r = parse_output("Конечно! Вот разбор:\nД: ошибка\nШ: s1-s1\nШ: s2-s2\nВ: q?", "RU")
    assert r.diag == "ошибка."


def test_correct_mode_fallback():
    r = parse_output("", "RU", mode="correct")
    assert "верн" in r.diag.lower()
