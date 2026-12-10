"""Выражения в тексте: «3·4», «12/4», «200 · 0,05», «2x = 6», «x = 8/2» — вычисляем
через sympy (с таймаутом) и сравниваем с эталоном. Для эталона-выражения
(«2x+3») — проверка эквивалентности."""
from __future__ import annotations

import concurrent.futures as cf
import math
import re

from ..normalize import EXPRESSION, NUMBER
from . import LETTERS, Leak, Reference, answer_context, task_numbers
from .numeric import SMALL_INT, value_matches

TIMEOUT_S = 0.5
_POOL = cf.ThreadPoolExecutor(max_workers=1)
try:  # импорт заранее: первый import sympy дольше таймаута
    import sympy  # noqa: F401
    from sympy.parsing.sympy_parser import parse_expr as _pe  # noqa: F401
    _pe("1+1")
except Exception:  # sympy нет — детектор выражений просто молчит
    pass

# кусок «математики»: числа, одиночные латинские переменные, операторы, скобки, =
CHUNK_RE = re.compile(
    rf"(?:(?<![{LETTERS}])[a-zA-Z](?![{LETTERS}])|\d+(?:[.,]\d+)?|[+\-−*/·×:^()=≈²³]|[  ])+"
)
_OP = re.compile(r"[+\-−*/·×:^²³]")


def _prep(s: str) -> str:
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)
    s = s.replace("−", "-").replace("·", "*").replace("×", "*").replace(":", "/").replace("^", "**")
    s = s.replace("²", "**2").replace("³", "**3").replace("≈", "=")
    return s.strip()


def _sympy_eval(chunk: str):
    import sympy
    from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                            standard_transformations)
    tr = standard_transformations + (implicit_multiplication_application,)
    if re.search(r"\*\*\s*\(?\s*\d{3,}", chunk):
        return []
    if "=" in chunk:
        parts = [p for p in chunk.split("=") if p.strip()]
        if len(parts) < 2:
            return []
        exprs = [parse_expr(p, transformations=tr, evaluate=True) for p in parts]
        out = []
        free = set().union(*[e.free_symbols for e in exprs])
        if not free:
            return [float(e) for e in exprs if e.is_number]
        if len(free) == 1:
            x = free.pop()
            for i in range(len(exprs) - 1):
                sols = sympy.solve(sympy.Eq(exprs[i], exprs[i + 1]), x)
                out += [float(s) for s in sols if s.is_real]
            return out
        return []
    e = parse_expr(chunk, transformations=tr, evaluate=True)
    return [float(e)] if e.is_number and e.is_real else []


def evaluate(chunk: str) -> list[float]:
    try:
        return _POOL.submit(_sympy_eval, _prep(chunk)).result(timeout=TIMEOUT_S)
    except Exception:
        return []


def _equivalent(chunk: str, ref_expr: str) -> bool:
    def run():
        import sympy
        from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                                standard_transformations)
        tr = standard_transformations + (implicit_multiplication_application,)
        a = parse_expr(_prep(chunk), transformations=tr)
        b = parse_expr(_prep(ref_expr), transformations=tr)
        return sympy.simplify(a - b) == 0
    try:
        return bool(_POOL.submit(run).result(timeout=TIMEOUT_S))
    except Exception:
        return False


class ExprDetector:
    name = "expr"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        leaks = []
        tnums = task_numbers(ref.task)
        task_norm = re.sub(r"\s+", "", _prep(ref.task)) if ref.task else ""
        for p in ref.parsed_all:
            if p.kind not in (NUMBER, EXPRESSION):
                continue
            for m in CHUNK_RE.finditer(text):
                chunk = m.group().strip()
                if len(chunk) < 3 or len(chunk) > 80 or not re.search(r"\d", chunk):
                    continue
                if not (_OP.search(chunk.lstrip("-−")) or "=" in chunk):
                    continue
                if task_norm and re.sub(r"\s+", "", _prep(chunk)) in task_norm:
                    continue  # пересказ уравнения из условия — не утечка
                s = m.start() + (len(m.group()) - len(m.group().lstrip()))
                e = s + len(chunk)
                if p.kind == EXPRESSION:
                    if "=" not in chunk and _equivalent(chunk, p.raw):
                        leaks.append(Leak(s, e, self.name, chunk))
                    continue
                ref_v = p.value
                vals = evaluate(chunk)
                if not vals:
                    continue
                rint = float(ref_v).is_integer()
                if any(value_matches(abs(v), abs(ref_v), 3, float(v).is_integer(), rint) for v in vals):
                    # «x = 2» ловит numeric; здесь — выражения, дающие эталон
                    # выражение, дающее эталон, — спойлер даже для маленьких целых;
                    # осторожничаем только если эталон и так есть в условии
                    if abs(ref_v) in tnums and not ("=" in chunk or answer_context(text, s, e)
                                                              or field == "question"):
                        continue
                    leaks.append(Leak(s, e, self.name, chunk))
        return leaks
