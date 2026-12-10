"""Числа: запятая/точка, разделители тысяч, округления до 2–3 значащих, допуск 0,5%,
дроби, проценты, научная запись (3·10^5, 3e5, 3×10⁵), единицы и перевод единиц
(2,5 т = 2500 кг — по таблице normalize, для неизвестных латинских единиц — pint).

Маленькие целые (|x| ≤ 10): только в «ответном» контексте или как отдельное число,
которого нет в условии (с единицей эталона / в конце фразы) — «2 шага», «x²» не режем.
Эталон, который есть в условии: только в «ответном» контексте.
"""
from __future__ import annotations

import math
import re

from ..normalize import NUMBER, Parsed, lookup_unit
from . import LETTERS, Leak, Reference, answer_context, task_numbers

TOL = 0.005
SMALL_INT = 10

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
NUM_RE = re.compile(
    rf"(?<![{LETTERS}\d^_])(?<!\d[.,])"
    r"(?P<sign>[-−+]?)"
    r"(?P<int>\d{1,3}(?:[   ]\d{3})+(?!\d)|\d+)"
    r"(?:[.,](?P<frac>\d+))?"
    r"(?:\s*(?:[eE](?P<exp>[-+−]?\d+)|[·*×]\s*10\s*(?:\^|\*\*)?\s*\(?(?P<exp2>[-+−]?\d+|[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)\)?))?"
    r"(?:\s*/\s*(?P<den>\d+)(?![.,]\d))?"
    r"(?P<pct>\s*%)?"
    rf"(?P<unit>\s?[{LETTERS}°/²³\^0-9]*[{LETTERS}°²³])?"
)


def scan_numbers(text: str):
    """→ [(start, end, value, unit_lookup|None, raw_unit, sig_digits, is_int, has_pct)]"""
    out = []
    for m in NUM_RE.finditer(text):
        intp = re.sub(r"[   ]", "", m.group("int"))
        frac = m.group("frac")
        try:
            v = float(f"{intp}.{frac}" if frac else intp)
        except ValueError:
            continue
        exp = m.group("exp") or m.group("exp2")
        if exp:
            exp = exp.translate(_SUP).replace("−", "-")
            try:
                if abs(int(exp)) > 300:
                    continue
                v *= 10 ** int(exp)
            except ValueError:
                pass
        if m.group("den"):
            d = int(m.group("den"))
            if d == 0:
                continue
            v = v / d
        if m.group("sign") in ("-", "−"):
            v = -v
        raw_unit = (m.group("unit") or "").strip()
        unit = None
        end = m.end()
        if raw_unit:
            unit = lookup_unit(raw_unit) or _pint_unit(raw_unit)
            if unit is None:
                if m.group("unit")[0] != " ":
                    continue  # «2x», «3a» — это не число с единицей
                end = m.end("unit") - len(m.group("unit"))  # хвост — обычное слово
                raw_unit = ""
        digits = (intp + (frac or "")).lstrip("0")
        sig = len(digits.rstrip("0")) if not frac else len(digits)
        is_int = not frac and not exp and not m.group("den")
        out.append((m.start(), end, v, unit, raw_unit, max(sig, 1), is_int, bool(m.group("pct"))))
    return out


_UREG = None


def _pint_unit(u: str):
    """Запасной путь для латинских единиц, которых нет в таблице normalize."""
    global _UREG
    if len(u) < 2 or not re.fullmatch(r"[A-Za-z/^0-9*]+", u):
        return None
    try:
        import pint
        if _UREG is None:
            _UREG = pint.UnitRegistry()
        q = _UREG.Quantity(1, u).to_base_units()
        return (u, str(q.dimensionality), float(q.magnitude))
    except Exception:
        return None


def round_sig(x: float, sig: int) -> float:
    if x == 0:
        return 0.0
    return round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))


def value_matches(v: float, ref: float, sig: int, v_is_int: bool, ref_is_int: bool) -> bool:
    if ref == 0:
        return v == 0
    if v_is_int and ref_is_int:
        return v == ref
    if abs(v - ref) <= TOL * abs(ref):
        return True
    return sig >= 2 and math.isclose(round_sig(ref, sig), v, rel_tol=1e-9)


def ref_candidates(p: Parsed) -> list[tuple[float, str | None, bool]]:
    """(значение, размерность|None, целое?) для сравнения."""
    if p.kind != NUMBER or p.value is None:
        return []
    is_int = float(p.value).is_integer() and (p.decimals in (0, None))
    out = [(p.value, None, is_int)]
    if p.dim and p.si_value is not None:
        out.append((p.si_value, p.dim, float(p.si_value).is_integer()))
    if p.unit == "%":
        out.append((p.value / 100, None, False))
    return out


class NumericDetector:
    name = "numeric"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        leaks = []
        tnums = task_numbers(ref.task)
        for p in ref.parsed_all:
            cands = ref_candidates(p)
            if not cands:
                continue
            base = p.value
            small = abs(base) <= SMALL_INT and float(base).is_integer()
            in_task = abs(base) in tnums
            for (s, e, v, unit, raw_unit, sig, is_int, pct) in scan_numbers(text):
                vals = [v] + ([v / 100] if pct else [])
                hit = False
                for rv, rdim, rint in cands:
                    for vv in vals:
                        if unit is not None:
                            udim, factor = unit[1], unit[2]
                            if rdim is not None:
                                if udim != rdim:
                                    continue
                                vv = vv * factor
                            elif p.unit and p.dim and udim != p.dim:
                                continue
                        if value_matches(abs(vv), abs(rv), sig, is_int and not pct, rint):
                            hit = True
                if not hit:
                    continue
                ctx = answer_context(text, s, e) or field == "question"
                if small or in_task:
                    if not ctx:
                        tail = text[e:e + 2]
                        standalone_end = (not tail.strip()) or tail.lstrip()[:1] in ".;!?)"
                        if in_task or not (standalone_end or (unit and p.dim and unit[1] == p.dim)):
                            continue
                leaks.append(Leak(s, e, self.name, text[s:e]))
        return leaks
