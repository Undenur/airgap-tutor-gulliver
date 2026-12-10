"""Детерминированное извлечение конкретики из УСЛОВИЯ задачи (эталон сюда не передаётся).

- goal:   что найти («сила тяжести», "ауырлық күші") — подстрока условия, приведённая к им. падежу;
- data:   величины с числами и единицами («2,5 т», «k = 200 Н/м», «500 г»), подстроки условия;
- formulas: формулы веществ (H2O, NaOH, CO2);
- code:   фрагменты кода (range(2, 10, 2), for/while/print …);
- choices: варианты A–D (из leaks.choice);
- feature: признак для выбора варианта («щёлочь», "қышқыл");
- topics: темы по ключевым словам (molar, numsys, info, loop, electrons, equation, …).

Все строки — из условия, поэтому галлюцинаций здесь нет. Слоты для шаблонов — slots().
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import config as C

KZW = r"[\wәғқңөұүһіӘҒҚҢӨҰҮҺІ]"

# ----------------------------------------------------------------------------- цель: RU
_RU_VERBS = (r"(?:найдите|найди|найти|вычислите|вычисли|определите|определи|рассчитайте|рассчитай|"
             r"подсчитайте|посчитайте|укажите|запишите|переведите|выразите|оцените|сравните|упростите|решите|реши)")
_RU_STOP = r"(?:если|при|на|в|во|у|от|до|для|из|со|с|о|об|по|за|над|под|и|к|ко|который|которая|которое|которые|когда|чтобы|что|действующ\w*|необходим\w*)"
_RU_TAIL = rf"(?=[,.;:?!(\d\"«»]|\s+{_RU_STOP}\s|\s*$|\s+[A-Za-z$\\])"

# ----------------------------------------------------------------------------- цель: KZ
_KZ_VERBS = (r"(?:табыңыз|табыңдар|тап|табу|есептеңіз|есептеңдер|есепте|анықтаңыз|анықта|шешіңіз|шеш|"
             r"жазыңыз|жаз|аударыңыз|аудар|көрсетіңіз|салыстырыңыз|бағалаңыз)")
_KZ_ACC_TWO = ("ды", "ді", "ты", "ті", "ны", "ні")
_KZ_MOD = re.compile(r".*(лық|лік|дық|дік|тық|тік|лы|лі|ды|ді)$|^(орташа|толық|жалпы|молярлық|ауырлық|"
                     r"серпімділік|үйкеліс|кинетикалық|потенциалдық|ішкі|сыртқы)$")
_KZ_POSS3 = ("сы", "сі", "ы", "і")


@lru_cache(maxsize=1)
def _morph():
    try:
        import pymorphy3
        return pymorphy3.MorphAnalyzer()
    except Exception:  # noqa: BLE001
        return None


def _ru_nominative(words: list[str]) -> str:
    m = _morph()
    if not m:
        return " ".join(words)
    out, done = [], False
    for w in words:
        p = m.parse(w)[0]
        if not done and ({"NOUN", "ADJF", "PRTF"} & {p.tag.POS}):
            inf = p.inflect({"nomn"})
            if p.tag.POS == "NOUN":
                done = True
            out.append(inf.word if inf else w)
        else:
            out.append(w)
    return " ".join(out)


def _ru_np(s: str, max_words: int = 3) -> list[str]:
    words = []
    for w in s.split():
        if re.fullmatch(_RU_STOP, w, re.IGNORECASE) or not re.fullmatch(r"[а-яё\-]+", w, re.IGNORECASE):
            break
        words.append(w.lower())
        if len(words) >= max_words:
            break
    return words


def goal_ru(task: str) -> str | None:
    t = task or ""
    m = re.search(rf"\bчему\s+(?:будет\s+)?равн(?:а|о|ы|ен)\s+([а-яё\s\-]+?){_RU_TAIL}", t, re.IGNORECASE)
    if m:
        w = _ru_np(m.group(1))
        return " ".join(w) if w else None
    m = re.search(rf"\b{_RU_VERBS}\s+([а-яё\s\-]+?){_RU_TAIL}", t, re.IGNORECASE)
    if m:
        w = _ru_np(m.group(1))
        if w and w[0] not in ("уравнение", "число", "значение") or (w and len(w) > 1):
            return _ru_nominative(w).strip() or None
        if w:
            return _ru_nominative(w)
    m = re.search(r"\bсколько\s+([а-яё]+)", t, re.IGNORECASE)
    if m:
        noun = m.group(1).lower()
        if noun in ("раз",):
            return "число повторений"
        if noun not in ("будет", "получится", "составляет", "нужно", "надо", "всего"):
            return f"число {noun}"
    m = re.search(r"\b(?:какой|какая|какое|какие|какую|каким|каком|каков[аоы]?)\s+([а-яё]+(?:\s+[а-яё]+)?)", t, re.IGNORECASE)
    if m:
        w = _ru_np(m.group(1), 2)
        mm = _morph()
        if w and mm:
            # оставляем только существительное (+ согласованное прилагательное перед ним)
            keep = []
            for x in w:
                pos = mm.parse(x)[0].tag.POS
                keep.append(x)
                if pos == "NOUN":
                    break
            else:
                keep = keep[:1]
            return _ru_nominative(keep)
        return w[0] if w else None
    return None


def _kz_strip_acc(w: str) -> str | None:
    low = w.casefold()
    if low.endswith(("ын", "ін")):
        return w[:-1]
    if low.endswith(_KZ_ACC_TWO):
        return w[:-2]
    return None


def goal_kz(task: str) -> str | None:
    t = task or ""
    m = re.search(rf"((?:{KZW}+\s+)?)({KZW}+)\s+неге\s+тең", t, re.IGNORECASE)
    if m and not re.search(r"\d", m.group(2)):
        mod = m.group(1).strip()
        w = m.group(2)
        ok_mod = mod and len(mod) >= 3 and (_KZ_MOD.match(mod.casefold()) or not mod.casefold().endswith(
            ("дағы", "дегі", "тағы", "тегі", "ғы", "гі", "ның", "нің", "дың", "дің", "тың", "тің", "ы", "і")))
        return (f"{mod} {w}" if ok_mod else w).lower()
    m = re.search(rf"((?:{KZW}+\s+)?)({KZW}+)\s+{_KZ_VERBS}\b", t, re.IGNORECASE)
    if m:
        w = m.group(2)
        if not re.search(r"\d", w):
            base = _kz_strip_acc(w)
            if base and len(base) >= 3:
                mod = m.group(1).strip()
                if mod and _KZ_MOD.match(mod.casefold()) and not re.search(r"\d", mod):
                    base = f"{mod} {base}"
                return base.lower()
    m = re.search(rf"\b(?:неше|қанша)\s+({KZW}+)", t, re.IGNORECASE)
    if m:
        noun = m.group(1).lower()
        if noun in ("рет",):
            return "қайталану саны"
        if noun not in ("болады", "тең", "керек") and not noun.endswith(("қа", "ке", "ға", "ге", "та", "те", "да", "де")):
            return f"{noun} саны"
    m = re.search(rf"\bқай\s+({KZW}+)", t, re.IGNORECASE)
    if m:
        return m.group(1).lower()
    return None


GENERIC_GOALS = {"число", "значение", "ответ", "вещество", "газ", "сан", "мәні", "мән", "зат", "жауап",
                 "результат", "нәтиже", "x", "икс",
                 # не величины: «формула для величины «уравнение»» звучит нелепо — тогда без слота
                 "уравнение", "значение выражения", "выражение", "теңдеу", "өрнектің мәні", "өрнек"}


def goal(task: str, lang: str) -> str | None:
    g = goal_kz(task) if lang == C.LANG_KZ else goal_ru(task)
    if g and g.casefold() in GENERIC_GOALS:
        return None
    if g and (len(g) < 3 or len(g) > 60):
        return None
    return g


# ----------------------------------------------------------------------------- данные
_NUM = r"[-−]?\d+(?:[.,]\d+)?(?:\s*(?:·|\*|×|x)\s*10\^?[-−]?\d+)?"
_QTY = re.compile(
    rf"(?:(?P<sym>(?<![\w])[A-Za-zА-Яа-яα-ωΔ]{{1,3}}\w?)\s*=\s*)?(?P<num>(?<![\w.,]){_NUM})\s*"
    rf"(?P<unit>(?:[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІіΩμ°%]+[²³]?)(?:\s*/\s*[A-Za-zА-Яа-яҒғҚқ]+[²³]?)?)?")
_KZ_CASE = ("тан", "тен", "дан", "ден", "нан", "нен", "та", "те", "да", "де", "ға", "ге", "қа", "ке", "ның", "нің",
            "дың", "дің", "тың", "тің", "ты", "ті", "ды", "ді")


def _unit_ok(u: str) -> str | None:
    from .normalize import lookup_unit
    if not u:
        return None
    if lookup_unit(u):
        return u
    parts = re.split(r"\s*/\s*", u)
    if len(parts) == 2 and all(lookup_unit(x) or x in ("с²", "с2") for x in parts):   # Н/кг, Н/м, м/с²
        return u
    low = u.casefold()
    for suf in _KZ_CASE:          # «2 сағатта», «5 м-ге» → «сағат», «м»
        if low.endswith(suf) and len(u) > len(suf) and lookup_unit(u[: -len(suf)]):
            return u[: -len(suf)]
    if u == "%":
        return u
    return None


def data(task: str) -> list[str]:
    t = task or ""
    out = []
    code_spans = [m.span() for m in _CODE.finditer(t)]
    for m in _QTY.finditer(t):
        if any(a <= m.start() < b for a, b in code_spans):
            continue
        pre = t[max(0, m.start() - 1):m.start()]
        if pre and re.match(r"[A-Za-z]", pre):      # H2O, x2
            continue
        unit = _unit_ok((m.group("unit") or "").strip().rstrip("-"))
        sym = m.group("sym")
        if not unit and not sym:
            continue
        end = m.start("unit") + len(unit) if unit else m.end("num")
        s = t[m.start():end].strip()
        if s and s not in out:
            out.append(s)
    return out[:6]


# ----------------------------------------------------------------------------- формулы, код
_FORMULA = re.compile(r"(?<![A-Za-z\d])((?:[A-Z][a-z]?[\d₀-₉]*|\((?:[A-Z][a-z]?[\d₀-₉]*)+\)[\d₀-₉]*){2,}|[A-Z][a-z]?[\d₀-₉]+)(?![a-z\d])")
_CODE = re.compile(r"`[^`]+`|\b(?:for|while)\s+[A-Za-z_]\w*\s+in\s+[\x20-\x3E\x40-\x7E]*?\)|"
                   r"\b(?:range|len|print|input|int|str|sum)\s*\([^)]*\)|\b(?:while|if|def)\b[\x20-\x3E\x40-\x7E]+")


def formulas(task: str) -> list[str]:
    out = []
    for m in _FORMULA.finditer(task or ""):
        f = m.group(1)
        if re.fullmatch(r"[A-Z]", f) or f in out:
            continue
        if not re.search(r"[\d₀-₉]|[a-z]", f):   # «AB», «ABC» — вершины, не формулы
            continue
        out.append(f)
    return out[:6]


def code(task: str) -> list[str]:
    return [m.group(0).strip("` ").strip() for m in _CODE.finditer(task or "")][:3]


# ----------------------------------------------------------------------------- признак варианта
def feature(task: str, lang: str) -> str | None:
    t = task or ""
    if lang == C.LANG_KZ:
        m = re.search(rf"({KZW}+?)(?:ға|ге|қа|ке|на|не|а|е)\s+жатады", t, re.IGNORECASE)
        if m:
            return m.group(1).lower()
        m = re.search(rf"({KZW}+)\s+болып\s+табылады", t, re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return None
    m = re.search(r"\b(?:является|являются)\s+(?!ли\b)([а-яё]+)", t, re.IGNORECASE) or \
        re.search(r"\bотносится\s+к\s+([а-яё]+)", t, re.IGNORECASE)
    if m:
        return _ru_nominative([m.group(1).lower()])
    m = re.search(r"\b(необходим\w*|нужен|нужна|нужно)\s+для\s+([а-яё]+)", t, re.IGNORECASE)
    if m:
        return "нужен для " + m.group(2).lower()
    return None


# ----------------------------------------------------------------------------- темы
TOPICS = {
    "molar": r"молярн|\bмоль|молярлық|зат мөлшері|количеств\w* вещества",
    "numsys": r"двоичн|восьмеричн|шестнадцатеричн|систем\w* счислени|екілік|сегіздік|он алтылық|санау жүйе",
    "info": r"\bбайт|\bбит\b|\bбит[аов]|кбайт|мбайт|гбайт|кило?байт|\bbyte|\bbit\b",
    "loop": r"цикл|range\s*\(|\bfor\b|\bwhile\b",
    "electrons": r"электрон",
    "equation": r"уравнени|теңдеу",
    "reaction": r"реакци|коэффициент|теңестір",
    "acidbase": r"кислот|щёлоч|щелоч|основани|қышқыл|сілті|негіз",
    "geometry": r"площад|периметр|треугольник|прямоугольник|окружност|ауданы|периметр|үшбұрыш|тіктөртбұрыш|шеңбер|гипотенуз|катет",
    "kinematics": r"скорост|ускорени|путь|жылдамдық|үдеу|жол",
    "force": r"сил[аыу]|тяжест|упругост|давлени|күш|қысым|серпімділік",
    "electric": r"ток|напряжени|сопротивлени|кернеу|кедергі",
    "fraction": r"дроб|бөлшек|процент|пайыз",
}


def topics(task: str) -> set:
    t = task or ""
    return {k for k, rx in TOPICS.items() if re.search(rx, t, re.IGNORECASE)}


# ----------------------------------------------------------------------------- итог
@dataclass
class Extracted:
    lang: str
    goal: str | None = None
    data: list = field(default_factory=list)
    formulas: list = field(default_factory=list)
    code: list = field(default_factory=list)
    choices: dict = field(default_factory=dict)
    feature: str | None = None
    topics: set = field(default_factory=set)

    def q(self, s: str | None) -> str | None:
        """Кавычки для подстановки: RU «…», KZ "…"."""
        if not s:
            return None
        return f"\"{s}\"" if self.lang == C.LANG_KZ else f"«{s}»"

    def slots(self, d_prefer: str | None = None) -> dict:
        """Слоты шаблонов: goal, d1, d2, feature, f1 (формула), code — уже в кавычках; None если нет."""
        ds = list(self.data)
        if d_prefer == "nonsi":
            ds.sort(key=lambda x: 0 if re.search(r"(?<![A-Za-zА-Яа-я])(?:т|г|мг|км|см|мм|мин|ч|сағ|кН|кПа|МПа|мА|кВт|кДж|л|мл)\b", x) else 1)
        return {
            "goal": self.q(self.goal),
            "d1": self.q(ds[0]) if ds else None,
            "d2": self.q(ds[1]) if len(ds) > 1 else None,
            "feature": self.q(self.feature),
            "f1": self.q(self.formulas[0]) if self.formulas else None,
            "code": self.q(self.code[0]) if self.code else None,
        }


def extract(task: str, lang: str) -> Extracted:
    from .leaks.choice import extract_choices
    t = task or ""
    return Extracted(lang=lang, goal=goal(t, lang), data=data(t), formulas=formulas(t), code=code(t),
                     choices=extract_choices(t), feature=feature(t, lang), topics=topics(t))
