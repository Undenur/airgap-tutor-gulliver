"""Числа словами: RU (через леммы pymorphy3) и KZ (основа + падежный/притяжательный
суффикс). 0–1000, круглые (тысяча/мың, миллион), половина/жарты, четверть/ширек, полтора.
Маленькие целые и «один/бір» — только в «ответном» контексте (это ещё и артикль)."""
from __future__ import annotations

import re

from .. import config as C
from . import LETTERS, Leak, Reference, answer_context
from .numeric import SMALL_INT, ref_candidates, value_matches

RU_UNITS = {"ноль": 0, "нуль": 0, "один": 1, "два": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
            "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11, "двенадцать": 12,
            "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
            "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19, "двадцать": 20,
            "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60, "семьдесят": 70,
            "восемьдесят": 80, "девяносто": 90, "сто": 100, "двести": 200, "триста": 300,
            "четыреста": 400, "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
            "девятьсот": 900}
RU_MULT = {"тысяча": 1000, "миллион": 10 ** 6, "миллиард": 10 ** 9}
RU_FRAC = {"половина": 0.5, "четверть": 0.25, "полтора": 1.5, "треть": 1 / 3}
# pymorphy иногда даёт странные леммы у числительных — подстрахуемся формами
RU_FORMS = {"одна": 1, "одно": 1, "одного": 1, "одной": 1, "двух": 2, "двум": 2, "двумя": 2,
            "две": 2, "трёх": 3, "трех": 3, "четырёх": 4, "четырех": 4, "ста": 100, "сорока": 40,
            "девяноста": 90, "полторы": 1.5, "полутора": 1.5, "половину": 0.5, "половины": 0.5}

KZ_UNITS = {"нөл": 0, "бір": 1, "екі": 2, "үш": 3, "төрт": 4, "бес": 5, "алты": 6, "жеті": 7,
            "сегіз": 8, "тоғыз": 9, "он": 10, "жиырма": 20, "отыз": 30, "қырық": 40, "елу": 50,
            "алпыс": 60, "жетпіс": 70, "сексен": 80, "тоқсан": 90}
KZ_MULT = {"жүз": 100, "мың": 1000, "миллион": 10 ** 6, "миллиард": 10 ** 9}
KZ_FRAC = {"жарты": 0.5, "ширек": 0.25}
# допустимые окончания после основы числительного (падеж, мн. ч. не бывает)
KZ_SUFFIXES = ("", "ге", "ға", "ке", "қа", "не", "на", "ні", "ны", "ді", "ды", "ті", "ты", "де", "да",
               "те", "та", "ден", "дан", "тен", "тан", "нен", "нан", "дің", "дың", "тің", "тың",
               "нің", "ның", "мен", "бен", "пен", "і", "ы", "сі", "сы")
KZ_FALSE = {"оны", "онда", "оның", "онан", "одан", "оған", "біз", "бірі", "біреу", "жүзі", "жүзу",
            "үшін", "бесік", "алтын", "елу", "оның"}
KZ_FALSE.discard("елу")

_WORD = re.compile(rf"[{LETTERS}]+")
_MORPH = None


def _morph():
    global _MORPH
    if _MORPH is None:
        try:
            import pymorphy3
            _MORPH = pymorphy3.MorphAnalyzer()
        except Exception:
            _MORPH = False
    return _MORPH


def _ru_value(w: str):
    w = w.casefold().replace("ё", "е") if w.casefold() not in RU_FORMS else w.casefold()
    if w in RU_FORMS:
        return RU_FORMS[w], "u"
    cands = [w]
    m = _morph()
    if m:
        cands = [p.normal_form for p in m.parse(w)[:2]] + [w]
    for lem in cands:
        lem = lem.replace("ё", "е")
        if lem in RU_UNITS:
            return RU_UNITS[lem], "u"
        if lem in RU_MULT:
            return RU_MULT[lem], "m"
        if lem in RU_FRAC:
            return RU_FRAC[lem], "f"
    return None


def _kz_value(w: str):
    w = w.casefold()
    if w in KZ_FALSE:
        return None
    for table, kind in ((KZ_UNITS, "u"), (KZ_MULT, "m"), (KZ_FRAC, "f")):
        for stem, val in table.items():
            if w.startswith(stem) and w[len(stem):] in KZ_SUFFIXES:
                return val, kind
            # бір → біреу? (собирательные) не считаем; «екіге» и т.п. покрыты суффиксами
    return None


def parse_number_words(text: str, lang: str):
    """→ [(start, end, value)] для последовательностей числительных."""
    out = []
    words = list(_WORD.finditer(text))
    val_fn = _kz_value if lang == C.LANG_KZ else _ru_value
    i = 0
    while i < len(words):
        v = val_fn(words[i].group())
        if v is None:
            # в RU-тексте KZ-числа и наоборот тоже ловим
            v = (_ru_value if lang == C.LANG_KZ else _kz_value)(words[i].group())
        if v is None:
            i += 1
            continue
        if v[1] == "f":
            out.append((words[i].start(), words[i].end(), v[0]))
            i += 1
            continue
        start, total, cur, j = words[i].start(), 0, 0, i
        end = words[i].end()
        while j < len(words):
            vv = val_fn(words[j].group()) or (_ru_value if lang == C.LANG_KZ else _kz_value)(words[j].group())
            if vv is None or vv[1] == "f" or (j > i and text[words[j - 1].end():words[j].start()].strip()):
                break
            if vv[1] == "m":
                cur = (cur or 1) * vv[0]
                total += cur
                cur = 0
            else:
                cur += vv[0]
            end = words[j].end()
            j += 1
        out.append((start, end, total + cur))
        i = max(j, i + 1)
    return out


class WordsDetector:
    name = "words"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        leaks = []
        found = parse_number_words(text, ref.lang)
        if not found:
            return leaks
        for p in ref.parsed_all:
            for rv, rdim, rint in ref_candidates(p):
                for s, e, v in found:
                    if not value_matches(abs(v), abs(rv), 3, float(v).is_integer(), rint):
                        continue
                    small = abs(rv) <= SMALL_INT and rint
                    if small and not (answer_context(text, s, e) or field == "question"):
                        continue
                    leaks.append(Leak(s, e, self.name, text[s:e]))
        return leaks
