"""invertible_hint: подсказка, из которой эталон вычисляется по ответу ученика.

Утечка, если в выводе есть число k (в т.ч. «в k раз», «k есе», «×k») и
student·k, student/k, student±k ≈ эталон (допуск 0,5 %), либо явная команда сменить знак
при эталоне = −student, либо ответ ученика процитирован рядом с любым числовым множителем.
Числа из условия задачи как k не считаются (это данные, а не подсказка), кроме формы «в k раз».
"""
from __future__ import annotations

import math
import re

from . import GlobalLeak, Leak, Reference, task_numbers
from ..normalize import NUMBER, parse_answer
from .numeric import scan_numbers

TOL = 0.005
TIMES_RE = re.compile(
    r"(?:\bв\s*)?(\d[\d\s]*(?:[.,]\d+)?)\s*(?:раз[а]?\b|есе\b|times\b)|[×x*·]\s*(\d[\d\s]*(?:[.,]\d+)?)(?![\d.,]*\s*[a-zа-я])"
    r"|(?:умнож\w*|раздел\w*|көбейт\w*|бөл\w*)\s+(?:\w+\s+){0,2}на\s+(\d[\d\s]*(?:[.,]\d+)?)", re.IGNORECASE)
SIGN_RE = re.compile(
    r"противоположн\w*\s+знак|знак\w*\s+(?:на\s+)?противоположн|смени\w*\s+знак|помен\w*\s+знак|"
    r"знак\w*\s+должен|должен\s+быть\s+(?:положит|отрицат)|"
    r"қарама-қарсы\s+таңба|таңба\w*\s+(?:қарама-қарсы|өзгерт|ауыстыр)|минус\s+таста|"
    r"(?:поставь|добавь|убери)\s+минус|"
    r"знак\w*|таңба\w*|минус\w*|отрицательн\w*|положительн\w*|теріс\s+сан\w*|оң\s+сан\w*", re.IGNORECASE)


# ответ = ответ ученика ± 1: любое суждение о границе/крайнем элементе задаёт направление
BOUNDARY_RE = re.compile(
    r"прав\w*\s+границ|границ\w*\s+(?:не\s+)?включ|(?:не\s+)?включ\w*\s+(?:прав|последн|крайн|границ)"
    r"|крайн\w*|последн\w*\s+значени|лишн\w*|на\s+единицу|на\s+один\b|оң\s+шекара|шекара\w*\s+(?:кір|қамт)"
    r"|соңғы\s+мән|шеткі|бір\s+артық|бір\s+кем", re.IGNORECASE)


def _num(raw: str):
    p = parse_answer(raw)
    if p.kind == NUMBER and p.value is not None:
        return p.si_value if p.si_value is not None and p.dim else p.value, p
    return None, p


def _close(a: float, b: float) -> bool:
    return b != 0 and abs(a - b) <= TOL * abs(b) or (b == 0 and abs(a) < 1e-12)


def _ks(text: str):
    """(k, start, end, явная форма «в k раз»)"""
    out = []
    for s, e, v, unit, raw_unit, sig, is_int, pct in scan_numbers(text):
        if v and not unit:
            out.append((abs(v), s, e, False))
    for m in TIMES_RE.finditer(text):
        g = next(x for x in m.groups() if x)
        try:
            k = float(g.replace(" ", "").replace(",", "."))
        except ValueError:
            continue
        if k:
            out.append((k, m.start(), m.end(), True))
    return out


class InvertibleHintDetector:
    name = "invertible_hint"

    def _pair(self, ref: Reference):
        if not ref.student:
            return None
        sv, sp = _num(ref.student)
        rv, rp = _num(ref.raw)
        if sv is None or rv is None or sv == rv:
            return None
        if sp.dim and rp.dim and sp.dim != rp.dim:
            return None
        return sv, rv, sp

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        pr = self._pair(ref)
        if not pr or not text:
            return []
        sv, rv, sp = pr
        tn = task_numbers(ref.task)
        leaks = []
        for k, s, e, explicit in _ks(text):
            if k in (0, 1) and not explicit and not _close(sv + k, rv) and not _close(sv - k, rv):
                continue
            if not explicit and k in tn:
                continue
            if abs(k - abs(sv)) < 1e-9 or abs(k - abs(rv)) < 1e-9:
                continue  # само число ученика/эталона — дело numeric-детектора
            cands = [sv * k, sv / k, sv + k, sv - k, -sv * k, -sv / k]
            if explicit:   # «умножь на 1000», «в 4 раза»: данное условия × k тоже даёт эталон
                cands += [t * k for t in tn] + [t / k for t in tn if k]
            if any(_close(c, rv) for c in cands):
                leaks.append(Leak(s, e, self.name, text[s:e]))
        if abs(rv - sv) == 1 and float(rv).is_integer() and float(sv).is_integer():
            for m in BOUNDARY_RE.finditer(text):
                leaks.append(Leak(m.start(), m.end(), self.name + ":boundary", m.group(0)))
        if _close(-sv, rv):
            for m in SIGN_RE.finditer(text):
                leaks.append(Leak(m.start(), m.end(), self.name + ":sign", m.group(0)))
        return leaks


class StudentWithFactorDetector:
    """Глобальный: ответ ученика процитирован, и где-то в выводе есть числовой множитель «в k раз»/«×k»."""
    name = "invertible_hint:quote"

    def find_global(self, fields: dict, ref: Reference) -> list[GlobalLeak]:
        if not ref.student:
            return []
        sv, sp = _num(ref.student)
        if sv is None:
            return []
        texts = [("diag", 0, fields.get("diag", ""))] + \
                [("step", i, x) for i, x in enumerate(fields.get("steps", []))] + \
                [("question", 0, fields.get("question", ""))]
        quotes, factors = [], []
        for f, i, t in texts:
            for s, e, v, unit, raw_unit, sig, is_int, pct in scan_numbers(t):
                if v is not None and math.isclose(abs(v), abs(sp.value or sv), rel_tol=1e-9):
                    quotes.append((f, i, s, e, t[s:e]))
            for m in TIMES_RE.finditer(t):
                factors.append((f, i, m.start(), m.end(), m.group(0)))
        if quotes and factors:
            return [GlobalLeak(f, i, s, e, self.name, form) for f, i, s, e, form in quotes + factors]
        return []
