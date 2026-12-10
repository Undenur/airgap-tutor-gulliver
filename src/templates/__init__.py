"""Библиотека шаблонов: [предмет × тип ошибки × поле], 2–3 варианта, детерминированный выбор.

Термин из условия подставляется только в кавычках в именительном падеже
(RU: «сила тяжести»; KZ: "ауданы" шамасын …), чтобы не ломать окончания.
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

from .. import config as C

_DIR = os.path.dirname(os.path.abspath(__file__))
FIELDS = ("diagnosis", "steps", "question")
_KEY = {"diag": "diagnosis", "steps": "steps", "question": "question"}


@lru_cache(maxsize=4)
def load(lang: str) -> dict:
    import yaml
    name = "kz.yaml" if lang == C.LANG_KZ else "ru.yaml"
    with open(os.path.join(_DIR, name), encoding="utf-8") as f:
        return yaml.safe_load(f)


def _variants(lang: str, subject: str, etype: str, field: str) -> list:
    lib = load(lang)
    for scope in (subject, "any"):
        v = (lib.get(scope) or {}).get(etype, {}).get(field)
        if v:
            return v
    return lib["any"]["unknown"][field]


def _h(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def _fill(text: str, term: str | None) -> str:
    return text.replace("{term}", term or "")


def pick(lang: str, subject: str, etype: str, field: str, key: str, term: str | None = None):
    """field: diag|steps|question (или diagnosis). Возвращает строку или список шагов."""
    field = _KEY.get(field, field)
    vs = _variants(lang, subject, etype, field)

    def has_term(v):
        return "{term}" in (" ".join(v) if isinstance(v, list) else v)

    usable = [v for v in vs if term or not has_term(v)] or [v for v in vs if not has_term(v)] or vs
    v = usable[_h(f"{key}|{field}") % len(usable)]
    if isinstance(v, list):
        return [_fill(x, term) for x in v]
    return _fill(v, term)


def safe(lang: str, subject: str, etype: str, key: str) -> dict:
    """Безопасный набор без терминов: diag/steps/question."""
    return {f: pick(lang, subject, etype, f, key + "#safe", None) for f in ("diag", "steps", "question")}


# --------------------------------------------------------------------------
# Термин из условия
# --------------------------------------------------------------------------
_RU_VERBS = r"(?:решите|реши|найдите|найди|вычислите|вычисли|определите|определи|рассчитайте|рассчитай|чему\s+равн\w+)"
_KZ_VERBS = r"(?:табыңыз|табу|есептеңіз|есепте|анықтаңыз|анықта|шешіңіз|шеш|тап)"
_KZ_ACC_TWO = ("ды", "ді", "ты", "ті", "ны", "ні")
_KZ_MOD = re.compile(r".*(лық|лік|дық|дік|тық|тік)$|^(орташа|толық|жалпы|молярлық|ауырлық)$")


def extract_term(task: str, lang: str) -> str | None:
    task = task or ""
    if lang == C.LANG_KZ:
        m = re.search(rf"((?:[\wәғқңөұүһі]+\s+)?)([\wәғқңөұүһі]+)\s+{_KZ_VERBS}", task, re.IGNORECASE)
        if not m:
            return None
        w = m.group(2)
        if re.search(r"\d", w):
            return None
        low = w.casefold()
        if low.endswith(("ын", "ін")):
            w = w[:-1]
        elif low.endswith(_KZ_ACC_TWO):
            w = w[:-2]
        else:
            return None
        mod = m.group(1).strip()
        if mod and _KZ_MOD.match(mod.casefold()):
            w = f"{mod} {w}"
        return f"\"{w.lower()}\"" if len(w) >= 3 else None
    m = re.search(rf"{_RU_VERBS}\s+([а-яё\s]+?)(?=[,.;:?!(\d]|\s+(?:если|при|на|в|у|от|до|для|из|со|с|о|об|по|за|над|под|и|к)\s|\s*$|\s+[A-Za-z])",
                  task, re.IGNORECASE)
    if not m:
        return None
    words = m.group(1).split()[:3]
    if not words:
        return None
    try:
        from ..leaks.words import _morph
        morph = _morph()
    except Exception:
        morph = None
    if morph:
        out, done = [], False
        for w in words:
            p = morph.parse(w)[0]
            if not done and ({"NOUN", "ADJF", "PRTF"} & {p.tag.POS}):
                inf = p.inflect({"nomn"})
                if p.tag.POS == "NOUN":
                    done = True
                out.append(inf.word if inf else w)
            else:
                out.append(w)
        words = out
    term = " ".join(words).strip().lower()
    return f"«{term}»" if len(term) >= 3 else None
