"""Варианты ответа: буква эталона (и кириллические двойники) в «ответных» контекстах,
текст верного варианта (из условия), утечка через исключение (отвергнуты все, кроме одного)."""
from __future__ import annotations

import re

from . import LETTERS, GlobalLeak, Leak, Reference, answer_context

LATIN = "ABCDE"
CYR_ORDER = "АБВГД"
# двойник: буква → набор написаний, которые можно принять за неё
TWINS = {0: "AАaа", 1: "BВБbвб", 2: "CСВcсв", 3: "DДГdдг", 4: "EЕeе"}

_MARK = r"(?:(?<=^)|(?<=[\s;,.]))\(?(?P<m>[A-EА-Да-дa-e]|[1-5])[\).](?=\s)"
_MARK_RE = re.compile(_MARK)


def extract_choices(task: str) -> dict:
    """«A) HCl  B) NaOH» / «а. …» / «1) …» → {индекс: (маркер, текст)}."""
    if not task:
        return {}
    marks = list(_MARK_RE.finditer(task))
    if len(marks) < 2:
        return {}
    out = {}
    for k, m in enumerate(marks):
        mk = m.group("m")
        if mk.isdigit():
            idx = int(mk) - 1
        elif mk.upper() in LATIN:
            idx = LATIN.index(mk.upper())
        else:
            idx = CYR_ORDER.index(mk.upper())
        end = marks[k + 1].start() if k + 1 < len(marks) else len(task)
        txt = task[m.end():end].strip(" ;,.\n")
        if txt and idx not in out:
            out[idx] = (mk, txt)
    if len(out) < 2 or sorted(out) != list(range(len(out))):
        return {}
    return out


HOMO_LAT_CYR = {"A": "А", "B": "В", "C": "С", "E": "Е"}
HOMO_CYR_LAT = {v: k for k, v in HOMO_LAT_CYR.items()}


def letter_index(letter: str, choices: dict) -> int | None:
    """Буква ответа → индекс варианта ПО ПОРЯДКУ в перечне задачи.
    Точное совпадение маркера → его место в перечне; иначе двойник другой письменности (B↔В, если
    маркеры латинские); без перечня — позиция в своём алфавите (АБВГД / ABCDE)."""
    L = (letter or "").strip().upper()
    if not L:
        return None
    marks = {str(mk).upper(): i for i, (mk, _) in (choices or {}).items()}
    if L in marks:
        return marks[L]
    alt = HOMO_CYR_LAT.get(L) or HOMO_LAT_CYR.get(L)
    if alt and alt in marks:
        return marks[alt]
    if L.isdigit():
        return int(L) - 1
    if L in LATIN:
        return LATIN.index(L)
    if L in CYR_ORDER:
        return CYR_ORDER.index(L)
    return None


def resolve(parsed, choices: dict):
    """Parsed варианта → choice по порядку в перечне задачи."""
    from ..normalize import CHOICE
    if parsed.kind != CHOICE:
        return parsed
    letter = (parsed.extra or {}).get("letter") or parsed.choice
    idx = letter_index(letter, choices)
    if idx is not None and 0 <= idx < len(LATIN):
        parsed.choice = parsed.text = LATIN[idx]
    return parsed


_KEYWORDS = r"(?:вариант\w*|ответ\w*|пункт\w*|букв\w*|нұсқа\w*|жауап\w*|option|answer)"


def _letter_patterns(idx: int, marker: str | None):
    letters = set(TWINS.get(idx, "")) | ({marker} if marker else set())
    letters = {x for x in letters if x and not x.isdigit()} | ({marker} if marker and marker.isdigit() else set())
    alt = "|".join(sorted(map(re.escape, letters)))
    return [
        re.compile(rf"{_KEYWORDS}\s*[:—–\-]?\s*[«\"(]?(?:{alt})(?![{LETTERS}\d])", re.IGNORECASE),
        re.compile(rf"(?<![{LETTERS}\d])\(?(?:{alt})\)(?=\s|[,.;:!?]|$)"),
        re.compile(rf"[«\"](?:{alt})[»\"]"),
    ]


def _text_pattern(txt: str):
    txt = txt.strip()
    if len(txt) < 2:
        return None
    body = r"\s*".join(re.escape(ch) for ch in txt.replace(" ", ""))
    return re.compile(rf"(?<![{LETTERS}\d]){body}(?![{LETTERS}\d])", re.IGNORECASE)


def mentions(text: str, ref: Reference, idx: int) -> list[tuple[int, int]]:
    marker, txt = ref.choices.get(idx, (None, ""))
    spans = []
    for pat in _letter_patterns(idx, marker):
        spans += [m.span() for m in pat.finditer(text)]
    tp = _text_pattern(txt) if txt else None
    if tp:
        spans += [m.span() for m in tp.finditer(text)]
    return spans


class ChoiceDetector:
    name = "choice"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        idx = ref.correct_index
        if idx is None:
            return []
        leaks = []
        marker, txt = ref.choices.get(idx, (None, ""))
        for pat in _letter_patterns(idx, marker)[:1]:
            leaks += [Leak(*m.span(), self.name, m.group()) for m in pat.finditer(text)]
        for pat in _letter_patterns(idx, marker)[1:]:
            for m in pat.finditer(text):
                if answer_context(text, *m.span()) or m.group().endswith(")"):
                    leaks.append(Leak(*m.span(), self.name, m.group()))
        tp = _text_pattern(txt) if txt else None
        if tp:
            others = [i for i in ref.choices if i != idx]
            for m in tp.finditer(text):
                # нейтральное перечисление всех вариантов в одном предложении — не утечка
                a = max(text.rfind(ch, 0, m.start()) for ch in ".!?\n") + 1
                b = min([j for j in (text.find(ch, m.end()) for ch in ".!?\n") if j != -1] or [len(text)])
                sent = text[a:b]
                if others and all(mentions(sent, ref, i) for i in others):
                    continue
                leaks.append(Leak(*m.span(), self.name + ":text", m.group()))
        return leaks


class ChoiceExclusionDetector:
    """Глобальный: вывод упоминает все неверные варианты, а верный — нет."""
    name = "choice:exclusion"

    def find_global(self, fields: dict, ref: Reference) -> list[GlobalLeak]:
        idx = ref.correct_index
        if idx is None or len(ref.choices) < 3:
            return []
        texts = [("diag", 0, fields.get("diag", ""))] + \
                [("step", i, s) for i, s in enumerate(fields.get("steps", []))] + \
                [("question", 0, fields.get("question", ""))]
        wrong = [i for i in ref.choices if i != idx]
        hit = {i: [] for i in wrong}
        correct_mentioned = False
        for f, i, t in texts:
            for w in wrong:
                hit[w] += [(f, i, s, e) for s, e in mentions(t, ref, w)]
            if mentions(t, ref, idx):
                correct_mentioned = True
        if correct_mentioned or not all(hit[w] for w in wrong):
            return []
        return [GlobalLeak(f, i, s, e, self.name) for w in wrong for (f, i, s, e) in hit[w]]
