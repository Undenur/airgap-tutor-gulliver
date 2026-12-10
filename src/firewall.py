"""«Файрвол»: последний рубеж. Ищет эталон (и его формы) во всех полях вывода.

Найдено → вырезаем предложение (или шаг) с утечкой; если текст сломался —
подставляем запасной текст. Итог проверяется повторно; если утечка осталась —
полный запасной ответ, а в крайнем случае маскируем токены.

Детекторы — список функций `(text, ref) -> list[(start, end)]`.
Блок 1: сырой эталон, простые числовые формы (точка/запятая, округления,
разделители тысяч). Блок 2 дописывает в DETECTORS: эквиваленты (1/2, 50%,
научная запись), sympy, числа словами RU/KZ, варианты ответа, да/нет,
казахская морфология.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from . import config as C
from . import fallbacks
from .normalize import NUMBER, Parsed, clean, parse_answer

Span = tuple[int, int]


@dataclass
class Reference:
    raw: str
    parsed: Parsed
    lang: str = C.DEFAULT_LANG
    extra: list[str] = field(default_factory=list)   # доп. запрещённые строки (ответ ученика, если верный)

    @classmethod
    def build(cls, correct_raw: object, lang: str = C.DEFAULT_LANG, extra: list | None = None):
        raw = clean(correct_raw)
        extras = [clean(x) for x in (extra or []) if clean(x) and clean(x) != raw]
        return cls(raw=raw, parsed=parse_answer(raw), lang=lang, extra=extras)


Detector = Callable[[str, Reference], list]

# ----------------------------------------------------------------------------
# Формы и поиск
# ----------------------------------------------------------------------------
_LETTER = r"A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі"


def _string_pattern(s: str) -> re.Pattern | None:
    s = s.strip()
    if not s:
        return None
    parts = [re.escape(p) for p in s.split()]
    body = r"\s*".join(parts)
    flags = re.IGNORECASE if len(s) >= 3 else 0
    left = rf"(?<![{_LETTER}\d^_])(?<!\d[.,])" if re.match(rf"[{_LETTER}\d]", s) else ""
    right = rf"(?![{_LETTER}\d_])(?![.,]\d)(?!-[{_LETTER}])" if re.search(rf"[{_LETTER}\d]$", s) else ""
    return re.compile(left + body + right, flags)


def _sig_digits(s: str) -> int:
    d = s.lstrip("-").replace(".", "").lstrip("0")
    return len(d.rstrip("0")) if "." not in s else len(d)


def number_forms(v: float, decimals: int | None = None) -> set[str]:
    """Строковые формы числа (без знака): '2.5', '2,5', '2.50', '25 000', округления."""
    v = abs(v)
    forms: set[str] = set()
    if v == int(v) and v < 1e15:
        base = str(int(v))
        forms.add(base)
        if len(base) > 3:
            grouped = f"{int(v):,}"
            forms.add(grouped.replace(",", " "))
            forms.add(grouped.replace(",", " "))
            forms.add(grouped.replace(",", " "))
    else:
        txt = repr(round(v, 10))
        if "e" not in txt:
            forms.add(txt)
            # округления до 1..3 знаков, если в них ≥2 значащих цифр
            for k in range(1, 4):
                r = f"{v:.{k}f}"
                if float(r) != 0 and _sig_digits(r) >= 2:
                    forms.add(r)
                    forms.add(r.rstrip("0").rstrip("."))
        if decimals and decimals > 0:
            forms.add(f"{v:.{decimals}f}")
    out = set()
    for f in forms:
        if not f:
            continue
        out.add(f)
        if "." in f:
            out.add(f.replace(".", ","))
    return out


def _number_pattern(form: str) -> re.Pattern:
    body = ""
    for ch in form:
        if ch in ".,":
            body += "[.,]"
        elif ch in " \u00a0\u202f":
            body += "[ \u00a0\u202f]?"
        else:
            body += re.escape(ch)
    # не часть другого числа, не индекс/степень/переменная: x2, H2O, 2x, ^2, 2-қадам
    left = rf"(?<![\d{_LETTER}^_])(?<!\d[.,])"
    right = rf"(?![\d{_LETTER}_])(?![.,]\d)(?!-[{_LETTER}])"
    return re.compile(left + body + right)


def detect_raw(text: str, ref: Reference) -> list[Span]:
    spans: list[Span] = []
    for s in [ref.raw, *ref.extra]:
        pat = _string_pattern(s)
        if pat:
            spans += [m.span() for m in pat.finditer(text)]
    return spans


def detect_numeric(text: str, ref: Reference) -> list[Span]:
    spans: list[Span] = []
    parsed_list = [ref.parsed] + [parse_answer(x) for x in ref.extra]
    for p in parsed_list:
        if p.kind != NUMBER or p.value is None:
            continue
        for form in number_forms(p.value, p.decimals):
            spans += [m.span() for m in _number_pattern(form).finditer(text)]
    return spans


DETECTORS: list[Detector] = [detect_raw, detect_numeric]


def find_leaks(text: str, ref: Reference) -> list[Span]:
    if not text or not ref.raw and not ref.extra:
        return []
    spans: list[Span] = []
    for det in DETECTORS:
        try:
            spans += det(text, ref)
        except Exception:
            continue
    return sorted(set(spans))


def has_leak(fields: dict, ref: Reference) -> bool:
    return any(find_leaks(t, ref) for t in _iter_texts(fields))


def _iter_texts(fields: dict):
    yield fields.get("diag", "")
    yield from fields.get("steps", [])
    yield fields.get("question", "")


# ----------------------------------------------------------------------------
# Вырезание
# ----------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def _cut_sentences(text: str, ref: Reference) -> str:
    sents = _SENT_SPLIT.split(text)
    kept = [s for s in sents if not find_leaks(s, ref)]
    return " ".join(kept).strip()


def _usable(s: str) -> bool:
    return len(re.findall(rf"[{_LETTER}]", s)) >= 8


def _mask(text: str, ref: Reference) -> str:
    for a, b in reversed(find_leaks(text, ref)):
        text = text[:a] + "…" + text[b:]
    return text


@dataclass
class FirewallResult:
    fields: dict
    leaked_before: bool
    leaked_after: bool
    actions: list[str]


def apply(fields: dict, ref: Reference, mode: str = "wrong") -> FirewallResult:
    """fields: {'diag': str, 'steps': list[str], 'question': str}."""
    lang = ref.lang
    fb = fallbacks.get(lang, mode)
    actions: list[str] = []
    out = {"diag": fields.get("diag", ""), "steps": list(fields.get("steps", [])),
           "question": fields.get("question", "")}
    before = has_leak(out, ref)
    if before:
        for key in ("diag", "question"):
            if find_leaks(out[key], ref):
                cut = _cut_sentences(out[key], ref)
                if _usable(cut) and (key != "question" or "?" in cut):
                    out[key] = cut
                    actions.append(f"cut:{key}")
                else:
                    out[key] = fb[key]
                    actions.append(f"fallback:{key}")
        steps = []
        for st in out["steps"]:
            if find_leaks(st, ref):
                cut = _cut_sentences(st, ref)
                if _usable(cut):
                    steps.append(cut)
                    actions.append("cut:step")
                else:
                    actions.append("drop:step")
            else:
                steps.append(st)
        for extra in fb["steps"]:
            if len(steps) >= C.MIN_STEPS:
                break
            if extra not in steps:
                steps.append(extra)
                actions.append("fallback:step")
        out["steps"] = steps[: C.MAX_STEPS]

    if has_leak(out, ref):
        out = dict(fb)
        actions.append("fallback:all")
        if has_leak(out, ref):  # эталон — слово из запасного текста: маскируем
            out = {"diag": _mask(out["diag"], ref), "steps": [_mask(s, ref) for s in out["steps"]],
                   "question": _mask(out["question"], ref)}
            actions.append("mask")
    after = has_leak(out, ref)
    return FirewallResult(out, before, after, actions)
