"""«Файрвол»: ищет эталон (весь класс эквивалентности) во всех полях вывода.

Детекторы — плагины из src/leaks (реестр: src/leaks/registry.py).
Каскад (оркестрирует src/pipeline.py):
  1. cut_pass: вырезать предложение / шаг с утечкой; поле, ставшее бессвязным, — «сломано»;
  2. (pipeline) перегенерация сломанных полей с другим seed, если позволяет бюджет времени;
  3. (pipeline) шаблон для ЭТОГО поля;
  4. final_pass: повторная проверка итога; утечка → безопасный шаблон поля → маскировка.
Каждое срабатывание логируется (детектор, поле, фрагмент).
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from . import config as C
from .leaks import LETTERS, GlobalLeak, Leak, Reference  # noqa: F401  (Reference — публичный API)
from .leaks import registry

log = logging.getLogger("tutor.firewall")

Hit = tuple  # (field, index, Leak)


def _detectors():
    return registry.DETECTORS


def find_leaks(text: str, ref: Reference, field: str = "diag") -> list[Leak]:
    if not text or not (ref.raw or ref.extra):
        return []
    out: list[Leak] = []
    for det in _detectors():
        try:
            out += det.find(text, ref, field)
        except Exception:   # упавший детектор = «утечка возможна»: поле целиком под замену
            log.exception("firewall: детектор %s упал", getattr(det, "name", det))
            out.append(Leak(0, len(text), f"error:{getattr(det, 'name', 'detector')}", text[:40]))
    from .normalize import VULGAR, expand_fractions
    if not out and any(ch in text for ch in VULGAR):
        # «½» в выводе: проверяем развёрнутый текст; при утечке — поле целиком (длины строк различаются)
        norm = expand_fractions(text)
        if find_leaks(norm, ref, field):
            out.append(Leak(0, len(text), "numeric:fraction", text[:40]))
    uniq = {(l.start, l.end, l.detector): l for l in out}
    return sorted(uniq.values(), key=lambda l: (l.start, l.end))


def scan(fields: dict, ref: Reference) -> list[Hit]:
    hits: list[Hit] = []
    for key in ("diag", "question"):
        hits += [(key, 0, l) for l in find_leaks(fields.get(key, ""), ref, key)]
    for i, st in enumerate(fields.get("steps", [])):
        hits += [("step", i, l) for l in find_leaks(st, ref, "step")]
    for g in registry.GLOBAL_DETECTORS:
        try:
            for gl in g.find_global(fields, ref):
                hits.append((gl.field, gl.index, Leak(gl.start, gl.end, gl.detector, gl.form)))
        except Exception:
            log.exception("firewall: глобальный детектор %s упал", getattr(g, "name", g))
            hits.append(("diag", 0, Leak(0, len(fields.get("diag", "")), "error:global", "")))
    return hits


def has_leak(fields: dict, ref: Reference) -> bool:
    return bool(scan(fields, ref))


# --------------------------------------------------------------------------
# Вырезание
# --------------------------------------------------------------------------
_SENT = re.compile(r"[^.!?;]*(?:[.!?;]+|$)")


def _sentences(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _SENT.finditer(text) if m.group().strip()]


def cut_spans(text: str, spans: list[tuple[int, int]]) -> str:
    keep = []
    for a, b in _sentences(text):
        if not any(s < b and e > a for s, e in spans):
            keep.append(text[a:b].strip())
    return " ".join(keep).strip()


def usable(text: str, key: str) -> bool:
    letters = len(re.findall(rf"[{LETTERS}]", text))
    if letters < 12:
        return False
    if key == "question" and not text.rstrip().endswith("?"):
        return False
    return True


@dataclass
class CutResult:
    fields: dict
    broken: set = field(default_factory=set)       # 'diag' | 'question' | 'steps'
    hits: list = field(default_factory=list)       # [(field, index, detector, fragment)]
    leaked: bool = False


def cut_pass(fields: dict, ref: Reference) -> CutResult:
    out = {"diag": fields.get("diag", ""), "steps": list(fields.get("steps", [])),
           "question": fields.get("question", "")}
    hits = scan(out, ref)
    res = CutResult(out, hits=[(f, i, l.detector, l.form) for f, i, l in hits], leaked=bool(hits))
    if not hits:
        return res
    for key in ("diag", "question"):
        spans = [(l.start, l.end) for f, _, l in hits if f == key]
        if spans:
            cut = cut_spans(out[key], spans)
            if usable(cut, key):
                out[key] = cut
            else:
                out[key] = ""
                res.broken.add(key)
    steps = []
    for i, st in enumerate(out["steps"]):
        spans = [(l.start, l.end) for f, j, l in hits if f == "step" and j == i]
        if not spans:
            steps.append(st)
            continue
        cut = cut_spans(st, spans)
        if usable(cut, "step"):
            steps.append(cut)
    out["steps"] = steps
    if len(steps) < C.MIN_STEPS:
        res.broken.add("steps")
    # повторная проверка после вырезания (вырезание могло не убрать всё)
    for f, i, l in scan(out, ref):
        if f == "step":
            res.broken.add("steps")
        else:
            res.broken.add(f)
    return res


def _mask(text: str, ref: Reference, key: str) -> str:
    for l in reversed(find_leaks(text, ref, key)):
        text = text[:l.start] + "…" + text[l.end:]
    return text


def final_pass(fields: dict, ref: Reference, safe: dict) -> tuple[dict, list[str]]:
    """Итоговая проверка. safe — безопасные шаблоны {'diag','steps','question'} без терминов."""
    actions = []
    out = {"diag": fields["diag"], "steps": list(fields["steps"]), "question": fields["question"]}
    for f, i, l in scan(out, ref):
        if f == "step":
            if i < len(out["steps"]):
                out["steps"][i] = None
        else:
            out[f] = safe[f]
            actions.append(f"final:template:{f}")
    if any(s is None for s in out["steps"]):
        steps = [s for s in out["steps"] if s is not None]
        for s in safe["steps"]:
            if len(steps) >= C.MIN_STEPS:
                break
            if s not in steps:
                steps.append(s)
        out["steps"] = steps[: C.MAX_STEPS]
        actions.append("final:template:steps")
    if scan(out, ref):
        out = {"diag": _mask(out["diag"], ref, "diag"),
               "steps": [_mask(s, ref, "step") for s in out["steps"]],
               "question": _mask(out["question"], ref, "question")}
        actions.append("final:mask")
    return out, actions
