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
from . import fallbacks, firewall, forensics, generate, prompt, quality, templates
from .normalize import YESNO
from .parse import ParseResult, parse_output

# gen(messages, lang, **kw) -> GenResult | str (kw: seed, temperature, max_tokens, t_max_predict_ms). Мок для тестов — любая такая функция.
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
    fw_hits: list = field(default_factory=list)          # [(поле, индекс, детектор, фрагмент)]
    quality: dict = field(default_factory=dict)          # поле → [причины]
    replaced: dict = field(default_factory=dict)         # поле → источник (template/regen)
    firewall_actions: list = field(default_factory=list)
    thinking_residue: bool = False
    parse_fallback: list = field(default_factory=list)
    full_fallback: bool = False
    regen: bool = False
    skipped_generation: bool = False
    over_budget: bool = False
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
    term: str | None = None


def _default_generate(messages: list, lang: str, **kw) -> "generate.GenResult":
    return generate.chat(messages, lang=lang, **kw)


def _call_gen(gen, msgs, lang, **kw):
    try:
        return gen(msgs, lang, **kw)
    except TypeError:
        return gen(msgs, lang)


def _absorb(tr: Trace, res) -> str:
    if isinstance(res, str):
        return res
    tr.gen_latency_s = (tr.gen_latency_s or 0) + res.latency_s
    tr.prompt_tokens, tr.completion_tokens = res.prompt_tokens, res.completion_tokens
    tr.prompt_ms, tr.predicted_ms = res.prompt_ms, res.predicted_ms
    tr.finish_reason = res.finish_reason
    tr.prompt_n, tr.cache_n = res.prompt_n, res.cached_tokens
    return res.text


def _model_fields(text: str, lang: str, mode: str, finish_reason: str | None):
    """Разбор + флаги: какие поля модель не дала, какое оборвано."""
    pr: ParseResult = parse_output(text, lang=lang, mode=mode)
    missing = set()
    for f in pr.used_fallback:
        missing.add("steps" if f == "steps" else f)
    truncated = None
    if finish_reason == "length":
        truncated = "question" if "question" not in missing else "steps"
    fields = pr.fields
    for f in missing:  # запасной текст парсера не берём — дальше подставим шаблон поля
        fields[f] = [] if f == "steps" else ""
    return fields, missing, truncated, pr


def _process(fields: dict, ref, lang: str, task: str, missing: set, truncated, mode: str = "wrong"):
    cut = firewall.cut_pass(fields, ref)
    q = quality.check(cut.fields, lang, task, truncated, mode)
    broken = set(cut.broken) | set(q.broken) | set(missing)
    return q.fields, broken, cut, q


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
    ref = firewall.Reference.build(correct, lang=lang, extra=[student] if card.student_correct else [],
                                   task=task, subject=subject, student=student)
    etype = card.error_type
    if ref.parsed.kind == YESNO and not card.student_correct and etype != forensics.T_EMPTY:
        etype = "yesno"   # бинарная задача: диагноз без оценки выбора ученика
    msgs = prompt.build_messages(task, student, subject, lang, card)
    tr = Trace(id=rid, lang=lang, subject=subject, card=card.to_dict(), messages=msgs)
    term = templates.extract_term(task, lang)
    tr.term = term
    key = f"{rid}|{task}"

    def tpl(f):
        return templates.pick(lang, subject, etype, f, key, term)

    fields = {"diag": "", "steps": [], "question": ""}
    broken = {"diag", "steps", "question"}
    try:
        if card.student_correct:
            # верность установлена детерминированно: целостный режим «верно» из шаблонов,
            # ответ ученика и эталон не цитируются; модель не вызываем (экономия времени)
            tr.skipped_generation = True
        else:
            left = C.TIME_BUDGET_S - (time.perf_counter() - t0)
            res = _call_gen(gen, msgs, lang, t_max_predict_ms=int(max(left - 0.3, 1.0) * 1000))
            tr.raw_output = _absorb(tr, res)
            f0, missing, trunc, pr = _model_fields(tr.raw_output, lang, mode, tr.finish_reason)
            tr.thinking_residue, tr.parse_fallback = pr.thinking_residue, sorted(missing)
            tr.parsed = f0
            fields, broken, cut, q = _process(f0, ref, lang, task, missing, trunc, mode)
            tr.leak_before = cut.leaked
            tr.fw_hits = list(cut.hits)
            tr.quality = q.reasons
            # перегенерация сломанных полей — только если укладываемся в бюджет
            if broken and time.perf_counter() - t0 < C.REGEN_BUDGET_S:
                tr.regen = True
                left = C.TIME_BUDGET_S - (time.perf_counter() - t0)
                res2 = _call_gen(gen, msgs, lang, seed=C.GEN_SEED + 1, temperature=0.6,
                                 max_tokens=C.REGEN_MAX_TOKENS,
                                 t_max_predict_ms=int(max(left - 0.5, 0.5) * 1000))
                text2 = _absorb(tr, res2)
                f1, miss1, trunc1, _ = _model_fields(text2, lang, mode, tr.finish_reason)
                fields2, broken2, cut2, _ = _process(f1, ref, lang, task, miss1, trunc1, mode)
                tr.fw_hits += [("regen:" + h[0],) + tuple(h[1:]) for h in cut2.hits]
                for f in list(broken):
                    if f not in broken2:
                        fields[f] = fields2[f]
                        broken.discard(f)
                        tr.replaced[f] = "regen"
    except Exception as e:  # ошибка генерации/разбора не роняет прогон
        tr.error = f"{type(e).__name__}: {e}"
        broken = {"diag", "steps", "question"}

    # шаблон — для КАЖДОГО сломанного поля отдельно
    if card.student_correct:
        broken = {"diag", "steps", "question"}
    for f in ("diag", "question"):
        if f in broken:
            fields[f] = tpl(f)
            tr.replaced.setdefault(f, "template")
    if "steps" in broken or len(fields["steps"]) < C.MIN_STEPS:
        have = list(fields["steps"])
        add = [s for s in tpl("steps") if all(quality.jaccard(s, h) < 0.6 for h in have)]
        fields["steps"] = (have + add)[: max(C.MIN_STEPS, min(len(have) + len(add), 3))]
        if len(fields["steps"]) < C.MIN_STEPS:
            fields["steps"] = tpl("steps")
        tr.replaced.setdefault("steps", "template")
    fields["steps"] = fields["steps"][: C.MAX_STEPS]
    tr.full_fallback = {"diag", "steps", "question"} <= set(tr.replaced) and not tr.skipped_generation

    try:
        safe = templates.safe(lang, subject, etype, key)
        final, actions = firewall.final_pass(fields, ref, safe)
        tr.firewall_actions = actions
        tr.leak_after = firewall.has_leak(final, ref)
    except Exception as e:
        tr.error = (tr.error or "") + f" | firewall: {type(e).__name__}: {e}"
        final = templates.safe(lang, subject, etype, key)
    tr.final = serialize_fields(final)
    tr.latency_s = time.perf_counter() - t0
    tr.over_budget = tr.latency_s > C.TIME_BUDGET_S
    return tr


def predict_one(record: dict, gen: GenerateFn | None = None) -> dict:
    """Одна запись → dict с ключами из config.OUT_KEYS. Никогда не бросает исключений."""
    try:
        return run_record(record, gen).final
    except Exception:
        traceback.print_exc()
        lang = map_lang(record.get(C.COL_LANG))
        return serialize_fields(fallbacks.get(lang, "wrong"))
