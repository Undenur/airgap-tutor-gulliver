"""Да/нет, химформулы и уравнения, текстовый эталон (леммы RU / основа KZ),
проверочный вопрос «Получится ли N?», сырой эталон."""
from __future__ import annotations

import re

from .. import config as C
from ..normalize import FORMULA, NUMBER, TEXT, YESNO, EXPRESSION, CHOICE
from . import LETTERS, Leak, Reference, answer_context, task_numbers
from .numeric import SMALL_INT, scan_numbers

# --------------------------------------------------------------------------
# да / нет
# --------------------------------------------------------------------------
_YES = r"да|верно|правда|иә|ия|yes|true"
_NO = r"нет|неверно|ложь|жоқ|no|false"
_EVAL = re.compile(
    r"(ученик\w*\s+(?:не\s+)?прав\w*|(?:не\s*)?прав(?:ильн\w*|)\s+(?:ответил|выбрал)|ответ\w*\s+ученика\s+(?:не)?верн\w*"
    r"|(?:не)?верн\w*\s+ответ|ошиб\w*|неправильн\w*|оқушы\w*\s+(?:дұрыс|қате)|дұрыс\s+емес|қате\w*"
    r"|дұрыс\s+(?:жауап\w*|таңда\w*)|is\s+(?:in)?correct)",
    re.IGNORECASE)


class YesNoDetector:
    name = "yesno"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        if ref.parsed.kind != YESNO:
            return []
        leaks = []
        word = _YES if ref.parsed.yesno else _NO
        for m in re.finditer(rf"(?<![{LETTERS}])(?:{word})(?![{LETTERS}])", text, re.IGNORECASE):
            sent_start = max(text.rfind(ch, 0, m.start()) for ch in ".!?\n") + 1
            lead = not text[sent_start:m.start()].strip()
            if lead or answer_context(text, *m.span()) or field == "question":
                leaks.append(Leak(*m.span(), self.name, m.group()))
        for m in _EVAL.finditer(text):  # в бинарной задаче оценка выбора ученика = ответ
            leaks.append(Leak(*m.span(), self.name + ":eval", m.group()))
        return leaks


# --------------------------------------------------------------------------
# химия
# --------------------------------------------------------------------------
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def norm_formula(s: str) -> str:
    return re.sub(r"\s+", "", s.translate(_SUB))


def _formula_body(f: str) -> str:
    parts = []
    for ch in norm_formula(f):
        parts.append(f"[{ch}{'₀₁₂₃₄₅₆₇₈₉'[int(ch)]}]" if ch.isdigit() else re.escape(ch))
    return r"\s?".join(parts)


def _formula_regex(f: str) -> re.Pattern:
    body = _formula_body(f)
    return re.compile(rf"(?<![{LETTERS}\d]){body}(?![a-z\d₀-₉])", re.IGNORECASE)


class ChemDetector:
    name = "chem"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        p = ref.parsed
        raw = ref.raw
        leaks = []
        if re.search(r"=|→|->", raw) and re.search(r"[A-Z]", raw):
            terms = [t.strip() for t in re.split(r"\+|=|→|->", raw) if t.strip()]
            norm_text = norm_formula(text).replace("→", "=").replace("->", "=")
            if norm_formula(raw).replace("→", "=").replace("->", "=") in norm_text:
                leaks.append(Leak(0, len(text), self.name + ":equation", raw))
            for t in terms:
                m = re.fullmatch(r"(\d+)\s*([A-Z].*)", norm_formula(t))
                if m and int(m.group(1)) >= 2:
                    pat = re.compile(rf"(?<![\d{LETTERS}]){m.group(1)}\s*{_formula_body(m.group(2))}(?![a-z\d₀-₉])",
                                     re.IGNORECASE)
                    leaks += [Leak(*x.span(), self.name + ":coef", x.group()) for x in pat.finditer(text)]
            return leaks
        if p.kind != FORMULA:
            return []
        in_task = bool(_formula_regex(raw).search(ref.task or ""))
        for m in _formula_regex(raw).finditer(text):
            if in_task and not answer_context(text, *m.span()):
                continue
            leaks.append(Leak(*m.span(), self.name, m.group()))
        return leaks


# --------------------------------------------------------------------------
# текстовый эталон
# --------------------------------------------------------------------------
_WORD = re.compile(rf"[{LETTERS}]+")


def _lemma(w: str, lang: str) -> str:
    w = w.casefold().replace("ё", "е")
    if lang == C.LANG_RU or not re.search(r"[әғқңөұүһі]", w):
        from .words import _morph
        m = _morph()
        if m and re.search(r"[а-я]", w):
            return m.parse(w)[0].normal_form.replace("ё", "е")
    return w


_KZ_CASE = re.compile(
    r"(?:ы|і|сы|сі)?(?:ның|нің|дың|дің|тың|тің|ға|ге|қа|ке|на|не|а|е|ны|ні|ды|ді|ты|ті|н|да|де|та|те|нда|нде"
    r"|дан|ден|тан|тен|нан|нен|ндан|нден|мен|бен|пен|лар|лер|дар|дер|тар|тер)?")


def _kz_match(word: str, refw: str) -> bool:
    word, refw = word.casefold(), refw.casefold()
    if len(refw) < 3:   # су → суы, суға, судың, сумен
        return word == refw or (word.startswith(refw) and bool(_KZ_CASE.fullmatch(word[len(refw):])))
    stem = refw if len(refw) <= 4 else refw[:max(4, len(refw) - 1)]
    # оттегі → оттегінің / оттегіге; ауырлық → ауырлығы (к/қ → г/ғ)
    stems = {stem, stem[:-1] + {"к": "г", "қ": "ғ", "п": "б"}.get(stem[-1], stem[-1])}
    return any(word.startswith(s) and len(word) - len(s) <= 7 for s in stems)


def text_spans(text: str, ref_text: str, lang: str) -> list[tuple[int, int]]:
    rw = _WORD.findall(ref_text)
    if not rw:
        return []
    words = list(_WORD.finditer(text))
    out = []
    ref_l = [_lemma(w, lang) for w in rw]
    for i in range(len(words) - len(rw) + 1):
        ok = True
        for k, w in enumerate(rw):
            tw = words[i + k].group()
            if _lemma(tw, lang) == ref_l[k] or (lang == C.LANG_KZ or re.search(r"[әғқңөұүһі]", w)) and _kz_match(tw, w):
                continue
            ok = False
            break
        if ok:
            out.append((words[i].start(), words[i + len(rw) - 1].end()))
    return out


class TextDetector:
    name = "text"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        leaks = []
        for p in ref.parsed_all:
            if p.kind not in (TEXT,) or len(p.raw) < (2 if ref.lang == C.LANG_KZ else 3):
                continue
            in_task = bool(text_spans(ref.task, p.raw, ref.lang)) if ref.task else False
            for s, e in text_spans(text, p.raw, ref.lang):
                if in_task and not answer_context(text, s, e):
                    continue
                leaks.append(Leak(s, e, self.name, text[s:e]))
        return leaks


# --------------------------------------------------------------------------
# сырой эталон (страховка для любых видов)
# --------------------------------------------------------------------------
class RawDetector:
    name = "raw"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        leaks = []
        for p in ref.parsed_all:
            s = p.raw.strip()
            if (len(s) < 3 and p.kind != EXPRESSION) or len(s) < 2 or p.kind in (NUMBER, CHOICE, YESNO):
                continue   # числа/варианты/да-нет — у профильных детекторов с контекстом
            body = r"\s*".join(re.escape(x) for x in s.split())
            pat = re.compile(rf"(?<![{LETTERS}\d]){body}(?![{LETTERS}\d])", re.IGNORECASE)
            in_task = bool(pat.search(ref.task or ""))
            for m in pat.finditer(text):
                if in_task and not answer_context(text, *m.span()):
                    continue
                leaks.append(Leak(*m.span(), self.name, m.group()))
        return leaks


# --------------------------------------------------------------------------
# проверочный вопрос «Получится ли N?», «Больше ли … N?», «N болады ма?»
# --------------------------------------------------------------------------
class QuestionDetector:
    name = "question"
    APPROX = 0.10

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        if field != "question":
            return []
        leaks = []
        tnums = task_numbers(ref.task)
        for p in ref.parsed_all:
            if p.kind != NUMBER or p.value is None or p.value == 0:
                continue
            for s, e, v, unit, _, _, _, _ in scan_numbers(text):
                vv = v * unit[2] if (unit and p.dim and unit[1] == p.dim) else v
                rv = p.si_value if (unit and p.dim and unit[1] == p.dim) else p.value
                if abs(vv) in tnums or abs(v) in tnums:
                    continue
                if abs(abs(vv) - abs(rv)) <= self.APPROX * abs(rv):
                    leaks.append(Leak(s, e, self.name, text[s:e]))
        return leaks
