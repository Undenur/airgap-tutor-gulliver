"""«Криминалист»: сверяет ответ ученика с эталоном и выдаёт карточку.

Карточка идёт в промпт модели, поэтому в ней НИКОГДА нет значения эталона —
только тип ошибки и процессная подсказка («вероятна ошибка при переводе единиц»); точные множители — только в meta (логи).

Детекторы — список функций `(student, correct, ctx) -> Card | None`;
первый, вернувший карточку, побеждает. Блок 1: «совпадение» и «пустой ответ».
Блок 3 добавит: порядок величины / единицы, знак, обратная величина,
округление, соседний вариант, ×2 / ÷2 и т.п. — просто дописать в DETECTORS.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable

from . import config as C
from .normalize import (CHOICE, EMPTY, EXPRESSION, FORMULA, NUMBER, TEXT, YESNO, Parsed,
                        clean, parse_answer)

# Уверенность
ESTABLISHED = "established"   # установлено
PROBABLE = "probable"         # вероятно
UNKNOWN = "unknown"           # не установлено

# Типы ошибок
T_CORRECT = "correct"
T_EMPTY = "empty"
T_UNKNOWN = "unknown"
T_UNITS = "units"            # единицы / порядок величины (×10^k)
T_SIGN = "sign"              # знак
T_COEF = "coef"              # лишний/потерянный множитель (×2, ×½, ×3…)
T_RECIP = "reciprocal"       # обратная величина
T_ROUND = "rounding"         # округление / точность
T_ROOT = "lost_root"         # потерян корень / не все решения
T_INFO_UNITS = "info_units"  # Кбайт/КиБ (1000 vs 1024), биты/байты (×8)
T_CHEM_COEF = "chem_coef"    # коэффициенты в уравнении реакции
T_OFF_BY_ONE = "off_by_one"  # граница цикла / ±1
T_CHOICE = "choice"          # выбран не тот вариант
ERROR_TYPES = [T_INFO_UNITS, T_UNITS, T_SIGN, T_COEF, T_RECIP, T_ROUND, T_ROOT, T_CHEM_COEF, T_OFF_BY_ONE,
               T_CHOICE, T_CORRECT, T_EMPTY, T_UNKNOWN]

CONFIDENCE_TEXT = {
    C.LANG_RU: {ESTABLISHED: "установлено", PROBABLE: "вероятно", UNKNOWN: "не установлено"},
    C.LANG_KZ: {ESTABLISHED: "анықталды", PROBABLE: "ықтимал", UNKNOWN: "анықталмады"},
}


@dataclass
class Card:
    error_type: str
    confidence: str
    student_correct: bool = False
    evidence: dict = field(default_factory=dict)   # {LANG: текст без значения эталона}
    meta: dict = field(default_factory=dict)       # служебное (в промпт НЕ идёт)

    def evidence_text(self, lang: str) -> str:
        return self.evidence.get(lang) or self.evidence.get(C.LANG_RU, "")

    def to_dict(self) -> dict:
        return {"error_type": self.error_type, "confidence": self.confidence,
                "student_correct": self.student_correct, "evidence": self.evidence}


@dataclass
class Ctx:
    subject: str
    lang: str
    task: str = ""


Detector = Callable[[Parsed, Parsed, Ctx], "Card | None"]


# ----------------------------------------------------------------------------
# Сравнение «совпадает ли ответ с эталоном»
# ----------------------------------------------------------------------------
REL_TOL = 1e-6


def numbers_match(s: Parsed, c: Parsed) -> bool:
    if s.value is None or c.value is None:
        return False
    # обе с распознанными единицами: сравниваем в СИ, размерности должны совпасть
    if s.dim and c.dim:
        if s.dim != c.dim:
            return False
        same_unit = s.unit == c.unit
        a, b = (s.value, c.value) if same_unit else (s.si_value, c.si_value)
    elif s.unit and c.unit and not (s.dim and c.dim):
        # хотя бы одна единица не распознана — сравниваем текстово
        if s.unit.casefold().rstrip(".") != c.unit.casefold().rstrip("."):
            return False
        a, b = s.value, c.value
    else:
        # единица только у одного (ученик не написал единицы) — сравниваем числа
        a, b = s.value, c.value
    if a is None or b is None:
        return False
    # два целых в одной шкале сравниваются точно: 11100110 ≠ 11100111 (доп. код, двоичная запись),
    # хотя относительная разница < REL_TOL
    scaled = bool(s.dim and c.dim and s.unit != c.unit)
    if not scaled and float(a).is_integer() and float(b).is_integer():
        return a == b
    if math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12):
        return True
    # ученик точнее эталона: 0.3333 vs 0.33; 1/3 vs 0.33
    if c.decimals is not None and c.decimals >= 0 and (s.decimals is None or s.decimals == -1
                                                        or s.decimals > c.decimals):
        if s.dim and c.dim and s.unit != c.unit:
            return False  # единицы разные по масштабу — не округляем через СИ
        return round(a, c.decimals) == round(b, c.decimals)
    return False


def answers_match(s: Parsed, c: Parsed) -> bool:
    if s.is_empty or c.is_empty:
        return False
    if s.kind == NUMBER and c.kind == NUMBER:
        return numbers_match(s, c)
    if s.kind == CHOICE and c.kind == CHOICE:
        return s.choice == c.choice
    if s.kind == YESNO and c.kind == YESNO:
        return s.yesno == c.yesno
    if s.kind == FORMULA and c.kind == FORMULA:
        return s.text == c.text
    if s.kind == c.kind and s.kind in (TEXT, EXPRESSION):
        return s.text == c.text
    # разные виды: последняя попытка — нормализованная строка
    return s.raw.casefold().replace(" ", "") == c.raw.casefold().replace(" ", "")


# ----------------------------------------------------------------------------
# Детекторы
# ----------------------------------------------------------------------------
def detect_empty(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    if not s.is_empty:
        return None
    return Card(T_EMPTY, ESTABLISHED, evidence={
        C.LANG_RU: "Ученик не дал ответа.",
        C.LANG_KZ: "Оқушы жауап бермеді.",
    })


def detect_match(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    if not answers_match(s, c):
        return None
    return Card(T_CORRECT, ESTABLISHED, student_correct=True, evidence={
        C.LANG_RU: "Ответ ученика верный.",
        C.LANG_KZ: "Оқушының жауабы дұрыс.",
    })


# ----------------------------------------------------------------------------
# Детекторы типа ошибки (Блок 2). Доказательства — без значения эталона.
# ----------------------------------------------------------------------------
def _pair(s: Parsed, c: Parsed) -> tuple[float, float] | None:
    if s.kind != NUMBER or c.kind != NUMBER or s.value is None or c.value is None:
        return None
    if s.dim and c.dim:
        if s.dim != c.dim:
            return None
        if s.unit != c.unit:
            return (s.si_value, c.si_value)
    return (s.value, c.value)


def _card(t: str, conf: str, ru: str, kz: str, **meta) -> Card:
    return Card(t, conf, evidence={C.LANG_RU: ru, C.LANG_KZ: kz}, meta=dict(meta))


def detect_units(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or p[0] == 0 or p[1] == 0 or (p[0] > 0) != (p[1] > 0):
        return None
    k = math.log10(abs(p[0] / p[1]))
    kr = round(k)
    if kr == 0 or abs(k - kr) > 0.004:
        return None
    # точный множитель и направление — только в meta (логи), не в тексте для модели
    return _card(T_UNITS, PROBABLE,
                 "Вероятна ошибка при переводе единиц измерения или в порядке величины.",
                 "Өлшем бірліктерін аударуда немесе шаманың ретінде қате болуы ықтимал.", power=kr)


def detect_sign(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or p[1] == 0 or not math.isclose(p[0], -p[1], rel_tol=1e-6):
        return None
    return _card(T_SIGN, ESTABLISHED, "Вероятна ошибка в знаке: стоит проверить знаки при переносе слагаемых и раскрытии скобок.",
                 "Таңбада қате болуы ықтимал: қосылғыштарды көшіргенде және жақша ашқанда таңбаларды тексеру керек.")


def detect_reciprocal(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or p[1] in (0, 1, -1) or p[0] == 0 or not math.isclose(p[0] * p[1], 1, rel_tol=2e-3):
        return None
    return _card(T_RECIP, PROBABLE, "Ученик, вероятно, получил обратную величину (перепутал числитель и знаменатель).",
                 "Оқушы кері шаманы алған сияқты (алым мен бөлімді шатастырған).")


def detect_coef(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or p[1] == 0 or p[0] == 0:
        return None
    r = p[0] / p[1]
    for k in (2, 3, 4, 0.5, 1 / 3, 0.25, math.pi, 1 / math.pi):
        if math.isclose(r, k, rel_tol=2e-3):
            return _card(T_COEF, PROBABLE,
                         "Вероятно, в формуле потерян или добавлен лишний числовой множитель.",
                         "Формулада сандық көбейткіш түсіп қалған немесе артық қосылған болуы ықтимал.", ratio=r)
    return None


def detect_off_by_one(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or not all(float(x).is_integer() for x in p) or abs(p[0] - p[1]) != 1:
        return None
    if ctx.subject == C.SUBJ_CS:
        return _card(T_OFF_BY_ONE, ESTABLISHED,
                     "Вероятна ошибка на границе: включение или исключение крайнего значения цикла, диапазона или индекса.",
                     "Шекарада қате болуы ықтимал: цикл, аралық немесе индекстің шеткі мәнін қосу не қоспау.")
    return _card(T_OFF_BY_ONE, PROBABLE, "Вероятен просчёт в одном из действий.",
                 "Бір амалда есептеу қатесі болуы ықтимал.")


def detect_rounding(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    p = _pair(s, c)
    if not p or p[1] == 0 or p[0] == p[1]:
        return None
    rel = abs(p[0] - p[1]) / abs(p[1])
    if rel > 0.05 or (all(float(x).is_integer() for x in p) and abs(p[0] - p[1]) >= 1):
        return None
    return _card(T_ROUND, PROBABLE, "Вероятна ошибка округления или неточность в промежуточных вычислениях.",
                 "Дөңгелектеуде немесе аралық есептеулерде дәлсіздік болуы ықтимал.")


_SPLIT_LIST = re.compile(r"\s*(?:;|\bи\b|\bжәне\b|\bor\b|\bили\b|,\s+(?=[-+−]?\s*[a-zA-Z]?\d*\s*=?\s*[-+−]?\d))\s*")


def _values(raw: str) -> list[float]:
    raw = clean(raw)
    m = re.fullmatch(r"(?:[a-zA-Z]\w?\s*=\s*)?[±]\s*(.+)", raw)
    if m:
        p = parse_answer(m.group(1))
        return [p.value, -p.value] if p.value is not None else []
    out = []
    for part in _SPLIT_LIST.split(raw):
        p = parse_answer(part)
        if p.kind == NUMBER and p.value is not None:
            out.append(p.value)
    return out


def detect_lost_root(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    cv, sv = _values(c.raw), _values(s.raw)
    if len(cv) < 2 or not sv or len(sv) >= len(cv):
        return None
    if all(any(math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9) for y in cv) for x in sv):
        return _card(T_ROOT, ESTABLISHED, "Ученик нашёл не все решения: часть корней потеряна.",
                     "Оқушы барлық шешімді таппаған: түбірлердің бір бөлігі жоғалған.")
    return None


_TERM = re.compile(r"(\d*)\s*([A-Z][A-Za-z0-9()₀-₉]*)")


def _equation_terms(raw: str):
    raw = raw.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    if not re.search(r"=|→|->", raw):
        return None
    terms = [t.strip() for t in re.split(r"\+|=|→|->", raw) if t.strip()]
    parsed = []
    for t in terms:
        m = re.fullmatch(r"(\d*)\s*([A-Z][A-Za-z0-9()]*)", t.replace(" ", ""))
        if not m:
            return None
        parsed.append((int(m.group(1) or 1), m.group(2)))
    return parsed


def detect_chem_coef(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    ct, st = _equation_terms(c.raw), _equation_terms(s.raw)
    if not ct or not st or len(ct) != len(st):
        return None
    if [f for _, f in ct] == [f for _, f in st] and [k for k, _ in ct] != [k for k, _ in st]:
        return _card(T_CHEM_COEF, ESTABLISHED, "Формулы веществ в уравнении верные, но коэффициенты расставлены неправильно — уравнение не уравнено.",
                     "Теңдеудегі заттардың формулалары дұрыс, бірақ коэффициенттер қате қойылған — теңдеу теңестірілмеген.")
    return None


def detect_choice(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    if s.kind == CHOICE and c.kind == CHOICE and s.choice != c.choice:
        return _card(T_CHOICE, ESTABLISHED, "Ученик выбрал неверный вариант ответа.",
                     "Оқушы жауаптың қате нұсқасын таңдады.")
    return None


_INFO_UNIT = re.compile(r"(?:[кkКK]и?[бb]|[мmМM]и?[бb]|[гgГG]и?[бb]|байт|byte|бит|bit|кбайт|мбайт|гбайт)", re.IGNORECASE)


def detect_info_units(s: Parsed, c: Parsed, ctx: Ctx) -> Card | None:
    """Единицы информации: 1000 vs 1024 (Кбайт/КиБ) и биты vs байты (×8)."""
    if s.kind != NUMBER or c.kind != NUMBER or not s.value or not c.value:
        return None
    blob = " ".join([s.raw or "", c.raw or "", ctx.task or ""])
    if ctx.subject != C.SUBJ_CS and not _INFO_UNIT.search(blob):
        return None
    r = abs(s.value / c.value)
    for k in (1000 / 1024, 1024 / 1000, 8, 1 / 8, (1000 / 1024) ** 2, (1024 / 1000) ** 2):
        if math.isclose(r, k, rel_tol=2e-3):
            return _card(T_INFO_UNITS, ESTABLISHED,
                         "Вероятна ошибка в единицах информации: приставки кило-/мега- или соотношение битов и байтов.",
                         "Ақпарат бірліктерінде қате болуы ықтимал: кило-/мега- қосымшалары немесе бит пен байт арақатынасы.",
                         ratio=r)
    return None


# Порядок важен: пусто → совпадение → конкретные ошибки → (fallback) не установлено.
DETECTORS: list[Detector] = [detect_empty, detect_match, detect_lost_root, detect_chem_coef,
                             detect_choice, detect_info_units, detect_sign, detect_units, detect_reciprocal,
                             detect_off_by_one, detect_coef, detect_rounding]


def fallback_card(s: Parsed, c: Parsed, ctx: Ctx) -> Card:
    return Card(T_UNKNOWN, UNKNOWN, evidence={
        C.LANG_RU: "Ответ ученика неверный; тип ошибки не установлен.",
        C.LANG_KZ: "Оқушының жауабы қате; қатенің түрі анықталмады.",
    })


def analyze(student_raw: object, correct_raw: object, subject: str = C.DEFAULT_SUBJECT,
            lang: str = C.DEFAULT_LANG, task: str = "") -> Card:
    from .leaks.choice import extract_choices, resolve
    ch = extract_choices(task or "")
    s = resolve(parse_answer(student_raw), ch)   # буквы — по порядку в перечне задачи
    c = resolve(parse_answer(correct_raw), ch)
    ctx = Ctx(subject=subject, lang=lang, task=task)
    for det in DETECTORS:
        try:
            card = det(s, c, ctx)
        except Exception:  # детектор не должен ронять пайплайн
            card = None
        if card is not None:
            card.meta.setdefault("student_kind", s.kind)
            card.meta.setdefault("correct_kind", c.kind)
            return card
    card = fallback_card(s, c, ctx)
    card.meta.update(student_kind=s.kind, correct_kind=c.kind)
    return card


__all__ = ["Card", "analyze", "answers_match", "DETECTORS", "EMPTY", "ESTABLISHED", "PROBABLE",
           "UNKNOWN", "CONFIDENCE_TEXT"]
