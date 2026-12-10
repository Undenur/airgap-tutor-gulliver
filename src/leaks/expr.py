"""Выражения в тексте: «3·4», «12/4», «200 · 0,05», «2x = 6», «x = 8/2» — вычисляем
через sympy (с таймаутом) и сравниваем с эталоном. Для эталона-выражения
(«2x+3») — проверка эквивалентности."""
from __future__ import annotations

import logging
import math
import re

from ..normalize import EXPRESSION, NUMBER
from . import LETTERS, Leak, Reference, answer_context, task_numbers
from .numeric import SMALL_INT, value_matches

# Без потоков: перед parse_expr — белый список символов и лимиты сложности; иначе «не проверено».
MAX_LEN = 60
MAX_POW = 10
MAX_DEPTH = 5
_SAFE_CHARS = re.compile(r"[0-9a-zA-Z+\-*/().= ]+")
log = logging.getLogger("tutor.expr")
UNCHECKED: list = []   # счётчик «не проверено» (для логов/eval)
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


def safe_for_sympy(s: str, equation: bool = False) -> bool:
    """Только цифры, одиночные латинские переменные, + - * / ( ) = . ; длина ≤ 60;
    степени — числом ≤ 10 (в уравнениях ≤ 2); вложенность скобок ≤ 5."""
    if not s or len(s) > MAX_LEN or not _SAFE_CHARS.fullmatch(s):
        return False
    if re.search(r"[a-zA-Z]{2,}", s):          # имена функций/атрибутов не пускаем
        return False
    if re.search(r"\*\*\s*\(?\s*[\da-zA-Z.]+\s*\)?\s*\*\*", s) or s.count("**") > 4:   # башни степеней
        return False
    for m in re.finditer(r"\*\*\s*(\S)", s):
        tail = s[m.start(1):]
        num = re.match(r"\d+", tail)
        if not num or int(num.group(0)) > (2 if equation else MAX_POW):
            return False
    depth = 0
    for ch in s:
        depth += ch == "("
        depth -= ch == ")"
        if depth > MAX_DEPTH or depth < 0:
            return False
    return True


def _unchecked(chunk: str):
    UNCHECKED.append(chunk)
    log.debug("expr: не проверено (вне белого списка/лимитов): %r", chunk[:80])
    return []


def _sympy_eval(chunk: str):
    if not safe_for_sympy(chunk, equation="=" in chunk):
        return _unchecked(chunk)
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
        return _sympy_eval(_prep(chunk))
    except Exception:
        return []


def _equivalent(chunk: str, ref_expr: str) -> bool:
    a_s, b_s = _prep(chunk), _prep(ref_expr)
    if not (safe_for_sympy(a_s) and safe_for_sympy(b_s)):
        _unchecked(chunk)
        return False

    def run():
        import sympy
        from sympy.parsing.sympy_parser import (implicit_multiplication_application, parse_expr,
                                                standard_transformations)
        tr = standard_transformations + (implicit_multiplication_application,)
        a = parse_expr(a_s, transformations=tr)
        b = parse_expr(b_s, transformations=tr)
        return sympy.simplify(a - b) == 0
    try:
        return bool(run())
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
