"""Разбор размеченного вывода модели:

    Д: ...
    Ш: ...   (в казахском промпте — Қ:)
    Ш: ...
    В: ...   (в казахском промпте — С:)

Принимаем любые метки обоих языков и латиницу, нумерацию, markdown-мусор,
остатки <think>, обрывы. Гарантируем 2–4 шага, непустые диагноз и вопрос
(запасной текст на нужном языке).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config as C
from . import fallbacks

_DIAG = r"Д|D|Диагноз|Diagnosis|Қате|Ошибка"
_STEP = r"Ш|Қ|S|Шаг|Қадам|Step"
_QUES = r"В|С|Q|Вопрос|Сұрақ|Question"
_TAG_RE = re.compile(
    rf"^\s*(?:[-*•#>]+\s*)?(?:\d{{1,2}}[.)]\s*)?(?:\*\*)?\s*(?P<tag>{_DIAG}|{_STEP}|{_QUES})\s*(?P<num>\d{{1,2}})?\s*"
    r"(?:\*\*)?\s*[:：.)\]]\s*(?:\*\*)?\s*(?P<body>.*)$",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?(</think>|$)", re.DOTALL | re.IGNORECASE)
_THINK_MARKERS = re.compile(r"</?think>|<\|im_(start|end)\|>|^\s*(assistant|user|system)\s*$",
                            re.IGNORECASE | re.MULTILINE)
_LEADING_ENUM = re.compile(r"^\s*(?:\d{1,2}\s*[.)\-:]|[-*•])\s+")
_MD = re.compile(r"\*\*|__|`+")
# Эхо шаблона/нумерации в начале строки: «Шаг 1:», «1-қадам.», «первый шаг —»,
# «в чём ошибка ученика (одно предложение) —», «Проверочный вопрос:».
_ECHO = re.compile(
    r"^\s*(?:"
    r"(?:шаг|қадам|step)\s*\d{0,2}\s*[:.)\-—–]"
    r"|\d{1,2}\s*-?\s*(?:шаг|қадам)\s*[:.)\-—–]?"
    r"|(?:первый|второй|третий|четв[её]ртый|бірінші|екінші|үшінші|төртінші)\s+(?:шаг|қадам)[^:—–\-]{0,25}[:—–\-]"
    r"|в\s+ч[её]м\s+ошибка\s+ученика[^—–:]*[—–:]"
    r"|оқушының\s+қатесі\s+неде[^—–:]*[—–:]"
    r"|(?:один\s+)?проверочный\s+вопрос(?:\s+ученику)?\s*[:—–\-]"
    r"|(?:бір\s+)?тексеру\s+сұрағы\s*[:—–\-]"
    r")\s*",
    re.IGNORECASE,
)

_DIAG_SET = {x.casefold() for x in _DIAG.split("|")}
_STEP_SET = {x.casefold() for x in _STEP.split("|")}
_QUES_SET = {x.casefold() for x in _QUES.split("|")}


@dataclass
class ParseResult:
    diag: str
    steps: list[str]
    question: str
    thinking_residue: bool = False
    used_fallback: list[str] = field(default_factory=list)   # какие поля пришлось подставить
    truncated: bool = False

    @property
    def fields(self) -> dict:
        return {"diag": self.diag, "steps": list(self.steps), "question": self.question}

    @property
    def full_fallback(self) -> bool:
        return {"diag", "question"} <= set(self.used_fallback) and "steps" in self.used_fallback


def _kind(tag: str) -> str:
    t = tag.casefold()
    if t in _DIAG_SET:
        return "diag"
    if t in _STEP_SET:
        return "step"
    return "question"


def _clean_line(s: str) -> str:
    s = _MD.sub("", s)
    s = _LEADING_ENUM.sub("", s)
    for _ in range(2):
        s = _ECHO.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.strip(" \"'«»")


def _finish_sentence(s: str) -> str:
    s = s.strip()
    if s and s[-1] not in ".!?…:;)»\"":
        s += "."
    return s


def parse_output(text: str, lang: str = C.DEFAULT_LANG, mode: str = "wrong") -> ParseResult:
    text = text or ""
    residue = bool(re.search(r"</?think>", text, re.IGNORECASE))
    text = _THINK_RE.sub("", text)
    text = _THINK_MARKERS.sub("", text)

    diag_parts: list[str] = []
    steps: list[str] = []
    q_parts: list[str] = []
    cur: str | None = None
    seen_question = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _TAG_RE.match(line)
        if m:
            kind = _kind(m.group("tag"))
            body = _clean_line(m.group("body"))
            if kind == "diag":
                if diag_parts and (steps or seen_question):
                    break  # модель начала второй ответ — отрезаем
                cur = "diag"
                if body:
                    diag_parts.append(body)
            elif kind == "step":
                if seen_question:
                    break
                cur = "step"
                if body:
                    steps.append(body)
                else:
                    steps.append("")
            else:
                cur = "question"
                seen_question = True
                if body:
                    q_parts.append(body)
            continue
        # строка без метки — продолжение текущего поля
        body = _clean_line(line)
        if not body:
            continue
        if cur == "diag":
            diag_parts.append(body)
        elif cur == "step" and steps:
            steps[-1] = (steps[-1] + " " + body).strip()
        elif cur == "question":
            q_parts.append(body)
            if "?" in body:
                cur = None  # дальше хвост — игнорируем
        # текст до первой метки игнорируем (вступления)

    fb = fallbacks.get(lang, mode)
    used: list[str] = []
    diag = " ".join(diag_parts).strip()
    question = " ".join(q_parts).strip()
    if "?" in question:
        question = question[: question.index("?") + 1].strip()
    steps = [s for s in (st.strip() for st in steps) if len(s) >= 3]
    # дубли
    dedup: list[str] = []
    for s in steps:
        if s.casefold() not in {d.casefold() for d in dedup}:
            dedup.append(s)
    steps = dedup

    truncated = False
    if not diag:
        diag = fb["diag"]
        used.append("diag")
    if not question or len(question) < 5:
        question = fb["question"]
        used.append("question")
        truncated = bool(steps)
    elif not question.endswith("?"):
        question = question.rstrip(" .;:,") + "?"
    if len(steps) < C.MIN_STEPS:
        used.append("steps")
        for extra in fb["steps"]:
            if len(steps) >= C.MIN_STEPS:
                break
            steps.append(extra)
    steps = [_finish_sentence(s) for s in steps[: C.MAX_STEPS]]
    diag = _finish_sentence(diag)
    return ParseResult(diag=diag, steps=steps, question=question, thinking_residue=residue,
                       used_fallback=used, truncated=truncated)
