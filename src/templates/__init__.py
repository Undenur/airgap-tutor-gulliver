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


SLOTS = ("goal", "d1", "d2", "feature", "f1", "code")
_SLOT_RE = re.compile(r"\{(" + "|".join(SLOTS) + r"|term)\}")
TOPIC_ORDER = ("info", "molar", "numsys", "loop", "electrons", "equation")


def _scopes(subject: str, topics=()) -> list:
    tops = [f"topic_{t}" for t in TOPIC_ORDER if t in (topics or ())]
    return tops + [subject, "any"]


def _variants(lang: str, subject: str, etype: str, field: str, topics=()) -> list:
    lib = load(lang)
    for scope in _scopes(subject, topics):
        v = (lib.get(scope) or {}).get(etype, {}).get(field)
        if v:
            return v
    return lib["any"]["unknown"][field]


def scope_of(lang: str, subject: str, etype: str, field: str, topics=()) -> str:
    lib = load(lang)
    for scope in _scopes(subject, topics):
        if (lib.get(scope) or {}).get(etype, {}).get(field):
            return scope
    return "any"


def _h(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def _needs(v) -> set:
    return set(_SLOT_RE.findall(" ".join(v) if isinstance(v, list) else v))


def _fill(text: str, slots: dict) -> str:
    return _SLOT_RE.sub(lambda m: slots.get(m.group(1)) or "", text)


def pick(lang: str, subject: str, etype: str, field: str, key: str, term: str | None = None,
         slots: dict | None = None, topics=(), info: dict | None = None):
    """field: diag|steps|question (или diagnosis). Возвращает строку или список шагов.
    Вариант со слотами берётся, если все его слоты извлечены (приоритет), иначе — без слотов.
    info (если передан) получает {'slotted': bool, 'scope': str}."""
    field = _KEY.get(field, field)
    sl = dict(slots or {})
    if term and not sl.get("goal"):
        sl["goal"] = term
    sl["term"] = sl.get("goal")
    have = {k for k, v in sl.items() if v}
    vs = _variants(lang, subject, etype, field, topics)
    slotted = [v for v in vs if _needs(v) and _needs(v) <= have]
    plain = [v for v in vs if not _needs(v)]
    pool = slotted or plain or vs
    v = pool[_h(f"{key}|{field}") % len(pool)]
    if info is not None:
        info["slotted"] = bool(slotted)
        info["scope"] = scope_of(lang, subject, etype, field, topics)
    if isinstance(v, list):
        return [_fill(x, sl) for x in v]
    return _fill(v, sl)


def safe(lang: str, subject: str, etype: str, key: str) -> dict:
    """Безопасный набор без слотов: diag/steps/question."""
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
