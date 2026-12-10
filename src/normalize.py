"""Разбор ответов: число+единицы, выражение, формула, вариант A–E, да/нет, текст.

Детерминированный модуль. Используется Криминалистом и Файрволом —
единственными, кто видит эталон.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# kind
EMPTY = "empty"
NUMBER = "number"
EXPRESSION = "expression"
FORMULA = "formula"
CHOICE = "choice"
YESNO = "yesno"
TEXT = "text"

_EMPTY_MARKERS = {
    "", "-", "—", "–", "nan", "none", "null", "n/a", "?", "??", "...", "…",
    "нет ответа", "не знаю", "незнаю", "хз", "пусто",
    "білмеймін", "жауап жоқ", "жоқ жауап",
}

_YES = {"да", "yes", "true", "верно", "правда", "иә", "ия", "иа", "дұрыс", "+"}
_NO = {"нет", "no", "false", "неверно", "ложь", "жоқ", "жок", "қате", "бұрыс"}

# Гомоглифы кириллица -> латиница для вариантов ответа. Б и Г — порядок АБВГ.
_CHOICE_MAP = {
    "A": "A", "B": "B", "C": "C", "D": "D", "E": "E",
    # кириллица — по порядку АБВГД (В — третий вариант); С и Е — латинские двойники
    "А": "A", "Б": "B", "В": "C", "Г": "D", "Д": "E", "С": "C", "Е": "E",
}

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
_SUPERSCRIPT_MAP = {"²": "^2", "³": "^3", "¹": "^1", "⁻": "^-"}

# Единицы: каноническое имя -> (размерность, множитель к СИ-базе)
_UNIT_TABLE: dict[str, tuple[str, float]] = {}


def _u(names: str, dim: str, factor: float) -> None:
    for n in names.split("|"):
        _UNIT_TABLE[n] = (dim, factor)


_u("м|m", "length", 1.0)
_u("км|km", "length", 1e3)
_u("дм|dm", "length", 0.1)
_u("см|cm", "length", 1e-2)
_u("мм|mm", "length", 1e-3)
_u("мкм|μm|um", "length", 1e-6)
_u("нм|nm", "length", 1e-9)
_u("м^2|м2|m^2|m2|кв.м", "area", 1.0)
_u("см^2|см2|cm^2|cm2", "area", 1e-4)
_u("мм^2|мм2|mm^2", "area", 1e-6)
_u("км^2|км2|km^2", "area", 1e6)
_u("м^3|м3|m^3", "volume", 1.0)
_u("см^3|см3|cm^3", "volume", 1e-6)
_u("дм^3|дм3", "volume", 1e-3)
_u("л|l|L", "volume", 1e-3)
_u("мл|ml|mL", "volume", 1e-6)
_u("кг|kg", "mass", 1.0)
_u("г|g", "mass", 1e-3)
_u("мг|mg", "mass", 1e-6)
_u("т|t", "mass", 1e3)
_u("ц", "mass", 100.0)
_u("с|s|сек|сек.", "time", 1.0)
_u("мс|ms", "time", 1e-3)
_u("мин|min|мин.", "time", 60.0)
_u("ч|h|час|часа|часов|сағ|сағ.|сағат", "time", 3600.0)
_u("м/с|m/s|м/сек", "speed", 1.0)
_u("км/ч|km/h|км/час|км/сағ", "speed", 1000 / 3600)
_u("см/с|cm/s", "speed", 1e-2)
_u("м/с^2|м/с2|m/s^2|m/s2", "accel", 1.0)
_u("Н|N", "force", 1.0)
_u("кН|kN", "force", 1e3)
_u("мН|mN", "force", 1e-3)
_u("МН|MN", "force", 1e6)
_u("Дж|J", "energy", 1.0)
_u("кДж|kJ", "energy", 1e3)
_u("МДж|MJ", "energy", 1e6)
_u("эВ|eV", "energy", 1.602176634e-19)
_u("Вт|W", "power", 1.0)
_u("кВт|kW", "power", 1e3)
_u("МВт|MW", "power", 1e6)
_u("Па|Pa", "pressure", 1.0)
_u("кПа|kPa", "pressure", 1e3)
_u("МПа|MPa", "pressure", 1e6)
_u("атм|atm", "pressure", 101325.0)
_u("Гц|Hz", "freq", 1.0)
_u("кГц|kHz", "freq", 1e3)
_u("МГц|MHz", "freq", 1e6)
_u("А|A", "current", 1.0)
_u("мА|mA", "current", 1e-3)
_u("В|V", "voltage", 1.0)
_u("кВ|kV", "voltage", 1e3)
_u("мВ|mV", "voltage", 1e-3)
_u("Ом|Ω|ом", "resistance", 1.0)
_u("кОм|kΩ", "resistance", 1e3)
_u("Кл|C", "charge", 1.0)
_u("Ф|F", "capacitance", 1.0)
_u("мкФ|μF|uF", "capacitance", 1e-6)
_u("моль|mol", "amount", 1.0)
_u("ммоль|mmol", "amount", 1e-3)
_u("кмоль|kmol", "amount", 1e3)
_u("г/моль|g/mol", "molar_mass", 1e-3)
_u("кг/моль|kg/mol", "molar_mass", 1.0)
_u("моль/л|mol/l|M", "concentration", 1.0)
_u("кг/м^3|кг/м3|kg/m^3|kg/m3", "density", 1.0)
_u("г/см^3|г/см3|g/cm^3|g/cm3", "density", 1e3)
_u("г/мл|g/ml", "density", 1e3)
_u("К|K", "temperature_k", 1.0)
_u("°C|°С|C°|градусов|градуса|градус|град", "temperature_c", 1.0)
_u("бит|bit|bits|бита|битов", "info", 1.0)
_u("байт|byte|bytes|B|байта|байтов|Б", "info", 8.0)
_u("Кбайт|КБ|KB|Кб|кбайт|KiB|килобайт", "info", 8.0 * 1024)
_u("Мбайт|МБ|MB|Мб|мбайт|MiB|мегабайт", "info", 8.0 * 1024 ** 2)
_u("Гбайт|ГБ|GB|Гб|гбайт|GiB|гигабайт", "info", 8.0 * 1024 ** 3)
_u("%|процент|процентов|процента|пайыз", "percent", 1.0)
_u("°|град.", "angle", 1.0)
_u("рад|rad", "angle_rad", 1.0)

_UNIT_LOWER = {k.lower(): k for k in _UNIT_TABLE}

_NUM_RE = re.compile(
    r"""^\s*
    (?P<sign>[-+−–]?)\s*
    (?P<int>\d{1,3}(?:[   ]\d{3})+|\d+)?
    (?:[.,](?P<frac>\d+))?
    (?:\s*(?:[eE](?P<exp>[-+−]?\d+)|\s*[*·×x]\s*10\s*\^?\s*\(?(?P<exp2>[-+−]?\d+)\)?))?
    \s*(?P<rest>.*?)\s*$""",
    re.VERBOSE,
)
_FRACTION_RE = re.compile(r"^\s*(?P<sign>[-+−]?)\s*(?P<a>\d+)\s*/\s*(?P<b>\d+)\s*(?P<rest>.*?)\s*$")
_ASSIGN_RE = re.compile(r"^\s*[a-zA-Zа-яА-Я][\w]{0,3}\s*(?:=|≈)\s*(?P<v>.+)$")
_FORMULA_RE = re.compile(r"^(?:\(?[A-Z][a-z]?\d*\)?\d*)+(?:[·*]\d*(?:[A-Z][a-z]?\d*)+)*$")
_EXPR_CHARS_RE = re.compile(r"[a-zA-Z]|[+\-*/^()√=<>≤≥]")


@dataclass
class Parsed:
    raw: str
    kind: str
    value: float | None = None
    unit: str | None = None          # каноническое имя единицы, как в _UNIT_TABLE
    dim: str | None = None
    si_value: float | None = None    # value в базовых единицах размерности
    decimals: int | None = None      # сколько знаков после запятой было записано
    choice: str | None = None
    yesno: bool | None = None
    text: str = ""                   # нормализованная строка для сравнения
    extra: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return self.kind == EMPTY


VULGAR = {"½": (1, 2), "⅓": (1, 3), "⅔": (2, 3), "¼": (1, 4), "¾": (3, 4), "⅕": (1, 5), "⅖": (2, 5),
          "⅗": (3, 5), "⅘": (4, 5), "⅙": (1, 6), "⅚": (5, 6), "⅛": (1, 8), "⅜": (3, 8), "⅝": (5, 8), "⅞": (7, 8)}
_VULGAR_RE = re.compile(r"(\d+)?\s*([" + "".join(VULGAR) + r"])")


def expand_fractions(s: str) -> str:
    """«½» → «1/2», «1½» → «3/2» (неправильная дробь, чтобы смешанное число читалось однозначно)."""
    def sub(m):
        n, d = VULGAR[m.group(2)]
        whole = int(m.group(1)) if m.group(1) else 0
        return f"{whole * d + n}/{d}"
    return _VULGAR_RE.sub(sub, s)


def clean(s: object) -> str:
    if s is None:
        return ""
    s = expand_fractions(str(s))
    s = unicodedata.normalize("NFKC", s) if any(c in s for c in "ﬁﬂ") else s
    s = s.replace(" ", " ").replace(" ", " ").replace("\t", " ")
    s = s.strip().strip('"').strip("'").strip()
    return re.sub(r"\s+", " ", s)


def _norm_text(s: str) -> str:
    s = s.casefold().replace("ё", "е")
    s = re.sub(r"[\s\.,;:!?\"'«»()\[\]{}]+", " ", s)
    return s.strip()


def lookup_unit(u: str) -> tuple[str, str, float] | None:
    """-> (каноническое имя, размерность, множитель) или None."""
    u = u.strip().rstrip(".").strip()
    for sup, rep in _SUPERSCRIPT_MAP.items():
        u = u.replace(sup, rep)
    u = u.replace(" ", "").replace("·", "*")
    if not u:
        return None
    if u in _UNIT_TABLE:
        d, f = _UNIT_TABLE[u]
        return u, d, f
    key = _UNIT_LOWER.get(u.lower()) if len(u) > 2 else None  # «a», «m» — регистр важен
    if key is not None:  # точное совпадение уже проверено выше (мН vs МН и т.п.)
        d, f = _UNIT_TABLE[key]
        return key, d, f
    return None


def _to_float(sign: str, i: str | None, frac: str | None, exp: str | None) -> float:
    i = (i or "0").replace(" ", "").replace(" ", "").replace(" ", "")
    s = f"{i}.{frac}" if frac else i
    v = float(s)
    if exp:
        v *= 10 ** int(exp.replace("−", "-"))
    if sign in ("-", "−", "–"):
        v = -v
    return v


def parse_number(s: str) -> tuple[float, int, str] | None:
    """'1,5 кг' -> (1.5, 1, 'кг'); '3/4' -> (0.75, None-ish, ''). Возвращает (value, decimals, rest)."""
    s = s.strip()
    m = _FRACTION_RE.match(s)
    if m and int(m.group("b")) != 0:
        v = int(m.group("a")) / int(m.group("b"))
        if m.group("sign") in ("-", "−"):
            v = -v
        return v, -1, m.group("rest")
    m = _NUM_RE.match(s)
    if not m or (m.group("int") is None and m.group("frac") is None):
        return None
    exp = m.group("exp") or m.group("exp2")
    v = _to_float(m.group("sign"), m.group("int"), m.group("frac"), exp)
    dec = len(m.group("frac")) if m.group("frac") else 0
    return v, dec, m.group("rest")


def parse_answer(raw: object) -> Parsed:
    s = clean(raw)
    # «2x», «3y», «-4a» — выражение с переменной, а не число с «единицей»
    if re.fullmatch(r"[-−]?\d+(?:[.,]\d+)?\s*[a-zA-Z]", s) and s[-1] in "xyzabcnk":
        return Parsed(raw=s, kind=EXPRESSION, text=s.replace(" ", ""))
    low = s.casefold().strip(" .!")
    if low in _EMPTY_MARKERS:
        return Parsed(raw=s, kind=EMPTY)

    # Вариант ответа: "B", "b)", "(C)", "ответ: Г", "вариант A"
    m = re.fullmatch(r"(?:(?:ответ|вариант|жауап|нұсқа)\s*[:\-]?\s*)?\(?([A-Ea-eА-ГДЕа-где])\)?[\.\)]?", s, re.I)
    if m:
        ch = _CHOICE_MAP.get(m.group(1).upper())
        if ch:
            return Parsed(raw=s, kind=CHOICE, choice=ch, text=ch, extra={"letter": m.group(1).upper()})

    if low in _YES:
        return Parsed(raw=s, kind=YESNO, yesno=True, text="yes")
    if low in _NO:
        return Parsed(raw=s, kind=YESNO, yesno=False, text="no")

    # "x = 5", "v ≈ 3 м/с" -> берём правую часть, если это число
    body = s
    m = _ASSIGN_RE.match(s)
    if m:
        body = m.group("v").strip()

    num = parse_number(body)
    if num is not None:
        value, dec, rest = num
        rest = rest.strip()
        if not rest:
            return Parsed(raw=s, kind=NUMBER, value=value, decimals=dec, si_value=value,
                          text=_fmt(value))
        u = lookup_unit(rest)
        if u is not None:
            name, dim, factor = u
            return Parsed(raw=s, kind=NUMBER, value=value, unit=name, dim=dim,
                          si_value=value * factor, decimals=dec, text=f"{_fmt(value)} {name}")
        # число + непонятный хвост: если хвост похож на выражение — это выражение
        if not _EXPR_CHARS_RE.search(rest) or re.fullmatch(r"[A-Za-zА-Яа-яёәғқңөұүһі/^0-9²³°]+\.?", rest):
            return Parsed(raw=s, kind=NUMBER, value=value, unit=rest, dim=None,
                          si_value=None, decimals=dec, text=f"{_fmt(value)} {rest.casefold()}")

    compact = s.translate(_SUBSCRIPTS).replace(" ", "")
    if _FORMULA_RE.fullmatch(compact) and any(c.isupper() for c in compact) and len(compact) <= 40:
        return Parsed(raw=s, kind=FORMULA, text=compact)

    if _EXPR_CHARS_RE.search(s) and re.search(r"\d|[a-zA-Z]", s) and not re.search(r"[а-яА-ЯәғқңөұүһіЁё]{3,}", s):
        return Parsed(raw=s, kind=EXPRESSION, text=_norm_expr(s))

    return Parsed(raw=s, kind=TEXT, text=_norm_text(s))


def _norm_expr(s: str) -> str:
    s = s.translate(_SUBSCRIPTS)
    for sup, rep in _SUPERSCRIPT_MAP.items():
        s = s.replace(sup, rep)
    s = s.replace("−", "-").replace("·", "*").replace("×", "*").replace("**", "^").replace(",", ".")
    return re.sub(r"\s+", "", s).lower()


def _fmt(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(round(v, 12))
