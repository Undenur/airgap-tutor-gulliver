"""admit(record, output) — последний шаг ВСЕХ путей возврата (run_record, predict_one, except-ветки).

Проверяет итоговый объект ровно в том виде, в каком он уйдёт в файл сдачи:
ключи из config, непустые поля, 2–4 различных законченных шага, вопрос с «?», язык записи,
повторная проверка утечек Файрволом по всем полям вместе. Любой провал или исключение →
нейтральный безопасный ответ (без оценки ученика и без подстановок из условия), который сам проходит admit.
"""
from __future__ import annotations

import hashlib
import logging
import re

from . import config as C

log = logging.getLogger("tutor.admit")

SAFE = {
    C.LANG_RU: [
        {"diag": "Разберём решение по шагам: важно понять, на каком этапе рассуждение расходится с условием.",
         "steps": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                   "Вспомни правило или формулу, которая связывает эти величины.",
                   "Выполни решение по одному действию и проверь каждое."],
         "question": "Какое правило нужно применить на первом шаге и почему?"},
        {"diag": "Давай проверим ход решения: важно обосновать каждый шаг.",
         "steps": ["Запиши условие задачи своими словами.",
                   "Назови правило, по которому выполняется каждое действие.",
                   "Сверь каждый шаг с этим правилом."],
         "question": "На каком правиле основан каждый шаг твоего решения?"},
    ],
    C.LANG_KZ: [
        {"diag": "Шешуді қадаммен талдайық: пайымдау қай кезеңде шартпен сәйкес келмейтінін түсіну маңызды.",
         "steps": ["Шартты қайта оқып, не берілгенін және нені табу керегін жаз.",
                   "Осы шамаларды байланыстыратын ережені немесе формуланы еске түсір.",
                   "Шешуді бір-бір амалдан орындап, әрқайсысын тексер."],
         "question": "Бірінші қадамда қандай ережені қолдану керек және неге?"},
        {"diag": "Шешу барысын тексерейік: әр қадамды негіздеу маңызды.",
         "steps": ["Есептің шартын өз сөзіңмен жаз.",
                   "Әр амал қай ережемен орындалатынын ата.",
                   "Әр қадамды сол ережемен салыстыр."],
         "question": "Шешуіңдегі әр қадам қандай ережеге негізделген?"},
    ],
}
_END = re.compile(r"[.!?…»\")]\s*$")


def _fields(out: dict) -> dict:
    steps = out.get(C.OUT_STEPS)
    if isinstance(steps, str):
        steps = [s for s in steps.split(C.STEPS_JOINER) if s.strip()]
    return {"diag": out.get(C.OUT_DIAGNOSIS), "steps": steps, "question": out.get(C.OUT_QUESTION)}


def _serialize(f: dict) -> dict:
    steps = list(f["steps"]) if C.STEPS_AS_LIST else C.STEPS_JOINER.join(f["steps"])
    return {C.OUT_DIAGNOSIS: f["diag"], C.OUT_STEPS: steps, C.OUT_QUESTION: f["question"]}


def _lang(record: dict) -> str:
    from .pipeline import record_lang
    return record_lang(record)


def check(record: dict, out: dict) -> list[str]:
    """Причины отказа (пусто = допущено). Исключения внутри проверки пробрасываются наружу."""
    from . import firewall, forensics, quality
    from .pipeline import map_subject
    bad: list[str] = []
    if not isinstance(out, dict) or list(out) != list(C.OUT_KEYS):
        return ["keys"]
    f = _fields(out)
    lang = _lang(record)
    if not isinstance(f["diag"], str) or len(f["diag"].strip()) < 10:
        bad.append("diag_empty")
    if not isinstance(f["question"], str) or not f["question"].strip().endswith("?"):
        bad.append("question")
    st = f["steps"]
    if not isinstance(st, list) or not C.MIN_STEPS <= len(st) <= C.MAX_STEPS:
        bad.append("steps_count")
    else:
        if any(not isinstance(s, str) or len(s.strip()) < 8 or not _END.search(s) for s in st):
            bad.append("steps_unfinished")
        if len({s.strip().casefold() for s in st}) != len(st):
            bad.append("steps_dup")
    if bad:
        return bad
    if any("…" in t or "..." in t for t in [f["diag"], f["question"], *st]):
        return ["ellipsis"]
    for t in [f["diag"], f["question"], *st]:
        if not quality.lang_ok(t, lang):
            bad.append("lang")
            break
    task = str(record.get(C.COL_TASK) or "")
    student = str(record.get(C.COL_STUDENT) or "")
    correct = record.get(C.COL_CORRECT)
    subject = map_subject(record.get(C.COL_SUBJECT))
    card = forensics.analyze(student, correct, subject=subject, lang=lang, task=task)
    ref = firewall.Reference.build(correct, lang=lang, extra=[student] if card.student_correct else [],
                                   task=task, subject=subject, student=student)
    hits = firewall.scan({"diag": f["diag"], "steps": st, "question": f["question"]}, ref)
    if hits:
        bad.append("leak:" + ",".join(sorted({h[2].detector for h in hits})))
    return bad


def safe_answer(record: dict) -> dict:
    lang = _lang(record) if isinstance(record, dict) else C.DEFAULT_LANG
    rid = str((record or {}).get(C.COL_ID, ""))
    variants = SAFE.get(lang, SAFE[C.LANG_RU])
    start = int(hashlib.md5(rid.encode("utf-8")).hexdigest()[:4], 16) % len(variants)
    order = [(start + i) % len(variants) for i in range(len(variants))]
    for i in order:
        out = _serialize(variants[i])
        try:
            if not check(record, out):
                return out
        except Exception:
            log.exception("admit: проверка безопасного ответа упала")
    # последний рубеж: самый короткий вариант без чисел и терминов
    return _serialize(variants[-1])


def admit(record: dict, out: dict, trace: dict | None = None) -> dict:
    """Возвращает out, если он проходит все проверки, иначе безопасный ответ. trace получает причины."""
    try:
        bad = check(record, out)
    except Exception as e:  # исключение в проверке = «утечка возможна»
        log.exception("admit: исключение при проверке записи %s", (record or {}).get(C.COL_ID))
        bad = [f"error:{type(e).__name__}"]
    if trace is not None:
        trace["admit"] = bad
    if not bad:
        return out
    log.warning("admit: запись %s заменена безопасным ответом: %s", (record or {}).get(C.COL_ID), bad)
    return safe_answer(record)
