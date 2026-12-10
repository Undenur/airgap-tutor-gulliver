"""Бинарные задачи: да/нет, ровно два варианта, сравнение двух величин, верно/неверно.

В таких задачах любая оценка выбора ученика («неверно», «наоборот», «почему 7 больше 4»)
сразу выдаёт ответ. Поэтому модель не вызывается, а все три поля — нейтральные шаблоны
о процедуре проверки, одинаковые для «ученик прав» и «ученик ошибся».
"""
from __future__ import annotations

import re

from .normalize import YESNO, parse_answer

TRUE_FALSE = {"верно", "неверно", "правильно", "неправильно", "истина", "ложь", "true", "false",
              "дұрыс", "бұрыс", "қате", "ақиқат", "жалған"}

COMPARE_RE = re.compile(
    r"какое\s+из\s+(?:двух\s+)?(?:чисел|значений|выражений|дробей)\s+(?:больше|меньше)"
    r"|что\s+больше|что\s+меньше|сравни\w*|какое\s+больше|какое\s+меньше|какая\s+из\s+\w+\s+(?:больше|меньше)"
    r"|(?:больше|меньше)\s*(?:ли|:)"
    r"|какое\s+(?:число|значение|выражение)\s+(?:больше|меньше)"
    r"|қай\s+\w+\s+(?:үлкен|кіші|көп|аз)|қайсысы\s+(?:үлкен|кіші|көп|аз)|салыстыр\w*|(?:үлкен|кіші)\s+(?:ме|ма|бе|ба)\b"
    r"|\bwhich\s+is\s+(?:greater|larger|smaller|bigger)|\bcompare\b", re.IGNORECASE)

# Маркеры вариантов: «A) … B) …», «А) … Б) …», «1) … 2) …», «а) … б) …»
OPT_RE = re.compile(r"(?:(?<=\s)|^)\(?([A-EА-ДA-Ea-eа-д1-6])[).]\s+\S")


def option_markers(task: str) -> list[str]:
    """Фактические маркеры вариантов в порядке перечня (без повторов)."""
    seen: list[str] = []
    for m in OPT_RE.finditer(task or ""):
        k = m.group(1).upper()
        if k not in seen:
            seen.append(k)
    return seen if len(seen) >= 2 else []


def kind(task: str, correct: object, student: object = "") -> str | None:
    """'yesno' | 'truefalse' | 'two_options' | 'compare' | None."""
    c = str(correct or "").strip()
    p = parse_answer(c)
    if p.kind == YESNO:
        return "yesno"
    if c.casefold().strip(".! ") in TRUE_FALSE:
        return "truefalse"
    if len(option_markers(task)) == 2:
        return "two_options"
    if COMPARE_RE.search(task or "") and _answer_from_task(c, task):
        return "compare"
    return None


_CMP_WORDS = {">", "<", "=", "больше", "меньше", "равно", "равны", "үлкен", "кіші", "тең", "көп", "аз"}


def _answer_from_task(c: str, task: str) -> bool:
    """Сравнение бинарно, только если эталон — одна из сравниваемых величин из условия или знак/слово сравнения."""
    cc = c.casefold().strip(" .")
    if cc in _CMP_WORDS:
        return True
    if not cc:
        return False
    t = re.sub(r"\s+", "", (task or "").casefold())
    return re.sub(r"\s+", "", cc) in t
