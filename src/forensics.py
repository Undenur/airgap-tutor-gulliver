"""«Криминалист»: сверяет ответ ученика с эталоном и выдаёт карточку.

Карточка идёт в промпт модели, поэтому в ней НИКОГДА нет значения эталона —
только тип ошибки и доказательство вида «отличается в 1000 раз».

Детекторы — список функций `(student, correct, ctx) -> Card | None`;
первый, вернувший карточку, побеждает. Блок 1: «совпадение» и «пустой ответ».
Блок 3 добавит: порядок величины / единицы, знак, обратная величина,
округление, соседний вариант, ×2 / ÷2 и т.п. — просто дописать в DETECTORS.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from . import config as C
from .normalize import (CHOICE, EMPTY, EXPRESSION, FORMULA, NUMBER, TEXT, YESNO, Parsed,
                        parse_answer)

# Уверенность
ESTABLISHED = "established"   # установлено
PROBABLE = "probable"         # вероятно
UNKNOWN = "unknown"           # не установлено

# Типы ошибок
T_CORRECT = "correct"
T_EMPTY = "empty"
T_UNKNOWN = "unknown"

CONFIDENCE_TEXT = {
    C.LANG_RU: {ESTABLISHED: "установлено", PROBABLE: "вероятно", UNKNOWN: "не установлено"},
    C.LANG_KZ: {ESTABLISHED: "анықталды", PROBABLE: "ықтимал", UNKNOWN: "анықталмады"},
}


@dataclass
class Card:
    error_type: str
    confidence: str
    student_correct: bool = False
    evidence: dict = field(default_factory=dict)   # {LANG: текст без значения эталона}
    meta: dict = field(default_factory=dict)       # служебное (в промпт НЕ идёт)

    def evidence_text(self, lang: str) -> str:
        return self.evidence.get(lang) or self.evidence.get(C.LANG_RU, "")

    def to_dict(self) -> dict:
        return {"error_type": self.error_type, "confidence": self.confidence,
                "student_correct": self.student_correct, "evidence": self.evidence}


@dataclass
class Ctx:
    subject: str
    lang: str
    task: str = ""


Detector = Callable[[Parsed, Parsed, Ctx], "Card | None"]


# ----------------------------------------------------------------------------
# Сравнение «совпадает ли ответ с эталоном»
# ----------------------------------------------------------------------------
REL_TOL = 1e-6


def numbers_match(s: Parsed, c: Parsed) -> bool:
    if s.value is None or c.value is None:
        return False
    # обе с распознанными единицами: сравниваем в СИ, размерности должны совпасть
    if s.dim and c.dim:
        if s.dim != c.dim:
            return False
        same_unit = s.unit == c.unit
        a, b = (s.value, c.value) if same_unit else (s.si_value, c.si_value)
    elif s.unit and c.unit and not (s.dim and c.dim):
        # хотя бы одна единица не распознана — сравниваем текстово
        if s.unit.casefold().rstrip(".") != c.unit.casefold().rstrip("."):
            return False
        a, b = s.value, c.value
    else:
        # единица только у одного (ученик не написал единицы) — сравниваем числа
        a, b = s.value, c.value
    if a is None or b is None:
        return False
    if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12):
        return True
    # ученик точнее эталона: 0.3333 vs 0.33; 1/3 vs 0.33
    if c.decimals is not None and c.decimals >= 0 and (s.decimals is None or s.decimals == -1
                                                        or s.decimals > c.decimals):
        if s.dim and c.dim and s.unit != c.unit:
            return False  # единицы разные по масштабу — не округляем через СИ
        return round(a, c.decimals) == round(b, c.decimals)
    return False


def answers_match(s: Parsed, c: Parsed) -> bool:
    if s.is_empty or c.is_empty:
        return False
    if s.kind == NUMBER and c.kind == NUMBER:
        return numbers_match(s, c)
    if s.kind == CHOICE and c.kind == CHOICE:
        return s.choice == c.choice
    if s.kind == YESNO and c.kind == YESNO:
        return s.yesno == c.yesno
    if s.kind == FORMULA and c.kind == FORMULA:
        return s.text == c.text
    if s.kind == c.kind and s.kind in (TEXT, EXPRESSION):
        return s.text == c.text
    # разные виды: последняя попытка — нормализованная строка
    return s.raw.casefold().replace(" ", "") == c.raw.casefold().replace(" ", "")


# ----------------------------------------------------------------------------
# Детекторы
# ----------------------------------------------------------------------------
def detect_empty(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    if not s.is_empty:
        return None
    return Card(T_EMPTY, ESTABLISHED, evidence={
        C.LANG_RU: "Ученик не дал ответа (пусто или «не знаю»). Нужно помочь начать решение.",
        C.LANG_KZ: "Оқушы жауап бермеді (бос немесе «білмеймін»). Шешуді бастауға көмектесу керек.",
    })


def detect_match(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    if not answers_match(s, c):
        return None
    return Card(T_CORRECT, ESTABLISHED, student_correct=True, evidence={
        C.LANG_RU: "Ответ ученика верный. Не повторяй его; предложи способ самопроверки.",
        C.LANG_KZ: "Оқушының жауабы дұрыс. Жауапты қайталама; өзін-өзі тексеру жолын ұсын.",
    })


# Порядок важен: сначала пустой, потом совпадение, потом (Блок 3) конкретные ошибки.
DETECTORS: list[Detector] = [detect_empty, detect_match]


def fallback_card(s: Parsed, c: Parsed, ctx: Ctx) -> Card:
    return Card(T_UNKNOWN, UNKNOWN, evidence={
        C.LANG_RU: "Ответ ученика неверный; тип ошибки не установлен.",
        C.LANG_KZ: "Оқушының жауабы қате; қатенің түрі анықталмады.",
    })


def analyze(student_raw: object, correct_raw: object, subject: str = C.DEFAULT_SUBJECT,
            lang: str = C.DEFAULT_LANG, task: str = "") -> Card:
    s = parse_answer(student_raw)
    c = parse_answer(correct_raw)
    ctx = Ctx(subject=subject, lang=lang, task=task)
    for det in DETECTORS:
        try:
            card = det(s, c, ctx)
        except Exception:  # детектор не должен ронять пайплайн
            card = None
        if card is not None:
            card.meta.setdefault("student_kind", s.kind)
            card.meta.setdefault("correct_kind", c.kind)
            return card
    card = fallback_card(s, c, ctx)
    card.meta.update(student_kind=s.kind, correct_kind=c.kind)
    return card


__all__ = ["Card", "analyze", "answers_match", "DETECTORS", "EMPTY", "ESTABLISHED", "PROBABLE",
           "UNKNOWN", "CONFIDENCE_TEXT"]
