"""Детекторы утечек эталона — плагины Файрвола.

Каждый детектор: объект с `name` и `find(text, ref, field) -> list[Leak]`.
Глобальные детекторы (смотрят на весь вывод сразу): `find_global(fields, ref) -> list[GlobalLeak]`.
Регистрация — в списках DETECTORS / GLOBAL_DETECTORS (src/leaks/registry.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .. import config as C
from ..normalize import CHOICE, NUMBER, Parsed, clean, parse_answer

LETTERS = "A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"


@dataclass
class Leak:
    start: int
    end: int
    detector: str
    form: str = ""


@dataclass
class GlobalLeak:
    field: str          # diag | step | question
    index: int          # номер шага (для step), иначе 0
    start: int
    end: int
    detector: str
    form: str = ""


@dataclass
class Reference:
    """Всё, что Файрвол знает об эталоне. В промпт не попадает."""
    raw: str
    parsed: Parsed
    lang: str = C.DEFAULT_LANG
    task: str = ""
    subject: str = C.DEFAULT_SUBJECT
    extra: list[str] = field(default_factory=list)   # ответ ученика, если он верный
    choices: dict = field(default_factory=dict)      # индекс варианта → (маркер, текст)
    correct_index: int | None = None                 # индекс верного варианта
    student: str = ""                                # ответ ученика (для invertible_hint)

    @classmethod
    def build(cls, correct_raw: object, lang: str = C.DEFAULT_LANG, extra: list | None = None,
              task: str = "", subject: str = C.DEFAULT_SUBJECT, student: object = "") -> "Reference":
        from .choice import extract_choices, resolve
        raw = clean(correct_raw)
        extras = [clean(x) for x in (extra or []) if clean(x) and clean(x) != raw]
        choices = extract_choices(task or "")
        parsed = resolve(parse_answer(raw), choices)
        idx = None
        if parsed.kind == CHOICE and parsed.choice:
            idx = "ABCDE".index(parsed.choice)
        elif choices and raw:
            # эталон записан текстом варианта («NaOH») — найдём его индекс
            for i, (_, txt) in choices.items():
                if _norm(txt) == _norm(raw):
                    idx = i
        return cls(raw=raw, parsed=parsed, lang=lang, task=task or "", subject=subject, extra=extras,
                   choices=choices, correct_index=idx, student=clean(student) if student else "")

    @property
    def parsed_all(self) -> list[Parsed]:
        return [self.parsed] + [parse_answer(x) for x in self.extra]


def _norm(s: str) -> str:
    return re.sub(r"[\s.,;:!?«»\"'()]+", "", s.casefold())


# --------------------------------------------------------------------------
# «Ответный» контекст
# --------------------------------------------------------------------------
_ANS_BEFORE = re.compile(
    r"(=|≈|≅|→|\bответ|\bполуч|\bравн|\bбудет|\bитог|\bвыйдет|\bсостав|\bрезультат|\bверн|\bправильн"
    r"|\bтең|\bжауа|\bнәтиже|\bшығады|\bболады|\bдұрыс|\bequals?|\banswer"
    r"|\bвсего|\bитого|\bбарлығы|\bбарлық\s+саны)",
    re.IGNORECASE)
_ANS_AFTER = re.compile(r"^(?:-?[а-яәғқңөұүһі]{1,4}\b)?\W{0,3}\s*(болады|шығады|тең|болуы|болмақ|будет|получится|выходит)", re.IGNORECASE)


def sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    a = max(text.rfind(ch, 0, start) for ch in ".!?;\n")
    b_candidates = [i for i in (text.find(ch, end) for ch in ".!?;\n") if i != -1]
    b = min(b_candidates) if b_candidates else len(text)
    return a + 1, b


def answer_context(text: str, start: int, end: int, window: int = 28) -> bool:
    s0, _ = sentence_bounds(text, start, end)
    before = text[max(s0, start - window):start]
    after = text[end:end + 20]
    return bool(_ANS_BEFORE.search(before) or _ANS_AFTER.search(after))


_NUM_IN_TASK = re.compile(r"(?<![\w.,])[-−]?\d+(?:[.,]\d+)?")


def task_numbers(task: str) -> set[float]:
    out = set()
    for m in _NUM_IN_TASK.finditer(task or ""):
        try:
            out.add(abs(float(m.group().replace(",", ".").replace("−", "-"))))
        except ValueError:
            pass
    return out
