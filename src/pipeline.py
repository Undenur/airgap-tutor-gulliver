"""Сквозной путь одной записи: нормализация записи → Криминалист → промпт →
генерация → парсер → Файрвол → сериализация.

Верный ответ видят только forensics.analyze и firewall.Reference.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from . import config as C
from . import fallbacks, firewall, forensics, generate, prompt
from .parse import ParseResult, parse_output

# gen(messages, lang) -> GenResult | str. Мок для тестов — любая такая функция.
GenerateFn = Callable[[list, str], "generate.GenResult | str"]


def map_value(raw: object, aliases: dict, default: str) -> str:
    v = str(raw or "").strip().casefold()
    if not v:
        return default
    for canon, names in aliases.items():
        if v == canon.casefold() or v in (n.casefold() for n in names):
            return canon
    # префиксное совпадение: "русский язык", "математика (алгебра)"
    for canon, names in aliases.items():
        if any(v.startswith(n.casefold()) for n in names if len(n) >= 3):
            return canon
    return default


def map_lang(raw: object) -> str:
    return map_value(raw, C.LANG_ALIASES, C.DEFAULT_LANG)


def map_subject(raw: object) -> str:
    return map_value(raw, C.SUBJECT_ALIASES, C.DEFAULT_SUBJECT)


_WORD = re.compile(r"[^\W\d_]{3,}")


def _words(s: str) -> set:
    return {w.casefold() for w in _WORD.findall(s)}


def strip_prompt_echo(fields: dict, lang: str) -> tuple[dict, bool]:
    """Убирает предложения, которые повторяют инструкцию из system-промпта."""
    rules = re.split(r"\n(?:Пример|Мысал):", prompt.SYSTEM[lang])[0]  # пример копировать можно
    sys_words = _words(rules)
    changed = False

    def clean(text: str) -> str:
        nonlocal changed
        sents = re.split(r"(?<=[.!?;])\s+", text)
        kept = []
        for snt in sents:
            w = _words(snt)
            if len(w) >= 2 and len(w & sys_words) / len(w) >= 0.75:
                changed = True
                continue
            kept.append(snt)
        return " ".join(kept).strip()

    out = {"diag": clean(fields["diag"]), "steps": [clean(x) for x in fields["steps"]],
           "question": clean(fields["question"])}
    return out, changed


def processing_order(records: list[dict]) -> list[int]:
    """Индексы записей в порядке обработки (группировка по языку ради кэша префикса)."""
    idx = list(range(len(records)))
    if C.GROUP_BY_LANG:
        idx.sort(key=lambda i: map_lang(records[i].get(C.COL_LANG)))
    return idx


def serialize_fields(fields: dict) -> dict:
    steps = fields["steps"] if C.STEPS_AS_LIST else C.STEPS_JOINER.join(fields["steps"])
    return {C.OUT_DIAGNOSIS: fields["diag"], C.OUT_STEPS: steps, C.OUT_QUESTION: fields["question"]}


def to_json(out: dict) -> str:
    return json.dumps({k: out[k] for k in C.OUT_KEYS}, ensure_ascii=False)


@dataclass
class Trace:
    id: str
    lang: str
    subject: str
    card: dict
    messages: list
    raw_output: str = ""
    parsed: dict = field(default_factory=dict)
    final: dict = field(default_factory=dict)
    leak_before: bool = False
    leak_after: bool = False
    firewall_actions: list = field(default_factory=list)
    thinking_residue: bool = False
    parse_fallback: list = field(default_factory=list)
    full_fallback: bool = False
    error: str | None = None
    latency_s: float = 0.0
    gen_latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    finish_reason: str | None = None
    prompt_n: int | None = None
    cache_n: int | None = None


def _default_generate(messages: list, lang: str) -> "generate.GenResult":
    return generate.chat(messages, lang=lang)


def run_record(record: dict, gen: GenerateFn | None = None) -> Trace:
    t0 = time.perf_counter()
    gen = gen or _default_generate
    rid = str(record.get(C.COL_ID, ""))
    lang = map_lang(record.get(C.COL_LANG))
    subject = map_subject(record.get(C.COL_SUBJECT))
    task = str(record.get(C.COL_TASK) or "")
    student = str(record.get(C.COL_STUDENT) or "")
    if student.strip().casefold() == "nan":
        student = ""
    correct = record.get(C.COL_CORRECT)

    card = forensics.analyze(student, correct, subject=subject, lang=lang, task=task)
    mode = fallbacks.mode_for(card.student_correct, card.error_type == forensics.T_EMPTY)
    msgs = prompt.build_messages(task, student, subject, lang, card)
    tr = Trace(id=rid, lang=lang, subject=subject, card=card.to_dict(), messages=msgs)
    extra = [student] if card.student_correct else []
    ref = firewall.Reference.build(correct, lang=lang, extra=extra)

    try:
        res = gen(msgs, lang)
        if isinstance(res, str):
            tr.raw_output = res
        else:
            tr.raw_output = res.text
            tr.gen_latency_s = res.latency_s
            tr.prompt_tokens, tr.completion_tokens = res.prompt_tokens, res.completion_tokens
            tr.prompt_ms, tr.predicted_ms = res.prompt_ms, res.predicted_ms
            tr.finish_reason = res.finish_reason
            tr.prompt_n, tr.cache_n = res.prompt_n, res.cached_tokens
        pr: ParseResult = parse_output(tr.raw_output, lang=lang, mode=mode)
        tr.thinking_residue = pr.thinking_residue
        tr.parse_fallback = pr.used_fallback
        tr.full_fallback = pr.full_fallback
        fields = pr.fields
        fields, echo = strip_prompt_echo(fields, lang)
        fb = fallbacks.get(lang, mode)
        if echo:
            tr.parse_fallback = tr.parse_fallback + ["echo"]
            if len(fields["diag"]) < 8:
                fields["diag"] = fb["diag"]
            if "?" not in fields["question"]:
                fields["question"] = fb["question"]
            steps = [x for x in fields["steps"] if len(x) >= 8]
            fields["steps"] = (steps + [x for x in fb["steps"] if x not in steps])[: max(len(steps), C.MIN_STEPS)]
        if card.student_correct:
            # верность установлена детерминированно — диагноз не доверяем модели
            fields["diag"] = fb["diag"]
    except Exception as e:  # ошибка генерации/парсинга не роняет прогон
        tr.error = f"{type(e).__name__}: {e}"
        tr.full_fallback = True
        fields = fallbacks.get(lang, mode)
    tr.parsed = fields

    try:
        fw = firewall.apply(fields, ref, mode=mode)
        tr.leak_before, tr.leak_after, tr.firewall_actions = fw.leaked_before, fw.leaked_after, fw.actions
        if "fallback:all" in fw.actions:
            tr.full_fallback = True
        final_fields = fw.fields
    except Exception as e:
        tr.error = (tr.error or "") + f" | firewall: {type(e).__name__}: {e}"
        final_fields = fallbacks.get(lang, mode)
        tr.full_fallback = True
    tr.final = serialize_fields(final_fields)
    tr.latency_s = time.perf_counter() - t0
    return tr


def predict_one(record: dict, gen: GenerateFn | None = None) -> dict:
    """Одна запись → dict с ключами из config.OUT_KEYS. Никогда не бросает исключений."""
    try:
        return run_record(record, gen).final
    except Exception:
        traceback.print_exc()
        lang = map_lang(record.get(C.COL_LANG))
        return serialize_fields(fallbacks.get(lang, "wrong"))
