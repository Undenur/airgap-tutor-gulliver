"""Контроль качества полей. Провал поля → замена шаблоном (оркестрирует pipeline).

Проверки: язык поля, обрыв/«…», служебные метки формата, длина, дубли шагов
(n-граммы), копии инструкции/примера из промпта, чёрный список общих вопросов,
вопрос — законченное предложение с «?», эвристика бессмыслицы для шагов.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config as C
from . import fallbacks, prompt

KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
KZ_STOP = {"және", "үшін", "бұл", "керек", "деп", "мен", "оның", "қандай", "жоқ", "болады", "емес",
           "қалай", "неше", "бар", "осы", "сол", "бойынша", "арқылы", "немесе", "ма", "ме", "ба", "бе",
           "па", "пе", "дейін", "кейін", "тең", "неге", "қай", "әр", "тексер", "жаз", "тап"}
RU_STOP = {"и", "в", "на", "не", "что", "как", "это", "для", "с", "по", "нужно", "если", "или", "чтобы",
           "ли", "какой", "какая", "какое", "какие", "сколько", "ответ", "из", "при", "его", "её", "их",
           "проверь", "найди", "запиши", "почему", "где", "все", "каждый", "это", "был", "была", "было"}

LEN = {"diag": (15, 260), "step": (12, 220), "question": (12, 220)}
_TAGS = re.compile(r"(?:^|\s)(?:Д|Ш|В|Қ|С|D|S|Q)\s*:", re.UNICODE)
_DANGLING = re.compile(
    r"(?:\s(?:и|а|но|или|в|на|с|к|по|для|от|до|из|что|как|чтобы|если|және|мен|бен|пен|немесе|үшін|деп))[.?!]?$",
    re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{2,}")

RU_ACTION = ("найд", "запиш", "вычисл", "провер", "подстав", "сравн", "перевед", "определ", "вспомн",
             "раздел", "умнож", "слож", "вычт", "примен", "состав", "посчит", "выпиш", "отмет", "оцен",
             "сформулир", "пересчит", "повтор", "рассмотр", "проанализ", "убед", "восстанов", "назов",
             "объясн", "обоснуй", "реш", "выдел", "посмотр", "сделай", "используй", "учти", "раскрой",
             "перенес", "сократ", "выраз", "построй", "нарисуй", "подбер", "уравня", "пройд", "отбрось",
             "свер", "округл", "начн", "уравн", "перечит", "выбер", "выбир", "перенос", "выполн", "посмотр", "определ", "найд", "отмет", "подсч", "пронумер", "распредел", "пройд", "обозна", "разбер", "убер", "заполн", "обрат", "исправ")
KZ_ACTION = ("тап", "жаз", "есепте", "тексер", "қой", "салыстыр", "аудар", "анықта", "түсір", "бөл",
             "көбейт", "қос", "азайт", "қолдан", "құр", "шеш", "ойла", "қара", "оқы", "ескер", "белгіле",
             "шығар", "көрсет", "сана", "бағала", "қайтала", "тұжырымда", "негізде", "ата", "түсіндір",
             "өт", "таста", "таңда", "жаса", "орында", "теңестір", "қысқарт", "алмастыр",
             "дөңгелекте", "баста", "қарастыр", "келтір", "таңда", "нөмірле", "бөл", "өт", "түзет", "толтыр", "ауыстыр")


def _words(s: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(s)]


def _ngrams(s: str, n: int = 3) -> set:
    w = _words(s)
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))} or ({tuple(w)} if w else set())


def jaccard(a: str, b: str, n: int = 3) -> float:
    x, y = _ngrams(a, n), _ngrams(b, n)
    return len(x & y) / len(x | y) if x and y else 0.0


_CARD_ECHO = re.compile(r"сенімділік|уверенност|\((?:анықталды|анықталмады|установлено|не установлено|вероятно|ықтимал)\)",
                        re.IGNORECASE)
_SPOILER = re.compile(r"(?:правильн|верн)\w*\s+ответ(?!а|ом|е)|ответ\s*:|дұрыс\s+жауап(?!тан|пен|қа)|жауабы?\s*:|correct answer",
                      re.IGNORECASE)
_CLAIM_OK = re.compile(
    r"(?<!не\s)(?<!не)(?:ответ\w*(?:\s+ученика)?\s+(?:верн|правильн)\w*|решено\s+правильно"
    r"|(?:это|является)\s+(?:правильн|верн)\w*\s+(?:значени|ответ|результат|вариант)\w*"
    r"|(?:выбрал|выбран|указал|нашёл|нашел|получил)\w*\s+(?:правильн|верн)\w*"
    r"|(?:правильн|верн)\w*\s+(?:значени|результат)\w*)"
    r"|(?:жауаб\w*\s+дұрыс|\d\s*дұрыс|дұрыс\s+шығар\w*|дұрыс\s+(?:мән|нәтиже|нұсқа)\w*)(?!\s*емес)", re.IGNORECASE)


def _stem_ngrams(s: str, n: int = 4) -> set:
    w = [x[:5] for x in _words(s)]
    return {tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))}


def _norm_q(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.casefold()).strip()


def _strip_quoted(s: str) -> str:
    return re.sub(r"[«\"][^»\"]*[»\"]", " ", s)


# --------------------------------------------------------------------------
# Язык
# --------------------------------------------------------------------------
def kz_score(s: str) -> tuple[int, int]:
    s = _strip_quoted(s)
    return sum(ch in KZ_LETTERS for ch in s), sum(w in KZ_STOP for w in _words(s))


def is_russian_sentence(s: str) -> bool:
    w = _words(_strip_quoted(s))
    kl, _ = kz_score(s)
    return len(w) >= 4 and kl == 0 and sum(x in RU_STOP for x in w) >= 1 and \
        all(re.fullmatch(r"[а-яё\-]+", x) for x in w if re.search(r"[а-яё]", x))


def lang_ok(s: str, lang: str) -> bool:
    if lang == C.LANG_KZ:
        kl, ks = kz_score(s)
        if kl == 0 and ks == 0:
            return False
        sents = [x for x in re.split(r"(?<=[.!?;])\s+", s) if x.strip()]
        return not any(is_russian_sentence(x) for x in sents)
    kl, _ = kz_score(s)
    return kl == 0


# --------------------------------------------------------------------------
# Чёрный список вопросов и копии промпта
# --------------------------------------------------------------------------
def _example_lines(lang: str) -> list[str]:
    return prompt.example_texts(lang)


def _rules(lang: str) -> str:
    return re.split(r"\n(?:Пример|Мысал):", prompt.SYSTEM[lang])[0]


BLACKLIST_EXTRA = {
    C.LANG_RU: ["Какое действие нужно выполнить с данными величинами?",
                "Какое правило или формула нужны для этой задачи?",
                "Как можно проверить этот ответ другим способом?",
                "Какое действие нужно выполнить с полученным числом, чтобы получить правильный ответ?",
                "Какой правильный ответ?", "Что нужно найти?", "Понятно ли тебе?",
                "Какой ответ получится?", "Чему равен ответ?"],
    C.LANG_KZ: ["Берілген шамалармен қандай амал орындау керек?",
                "Бұл есепке қандай ереже немесе формула керек?",
                "Бұл жауапты басқа жолмен қалай тексеруге болады?",
                "Дұрыс жауап қандай?", "Жауап неше болады?", "Түсінікті ме?"],
}


def blacklist(lang: str) -> set:
    qs = list(BLACKLIST_EXTRA.get(lang, []))
    ex = _example_lines(lang)
    if ex:
        qs.append(ex[-1])
    for mode in ("wrong", "empty", "correct"):
        qs.append(fallbacks.get(lang, mode)["question"])
    return {_norm_q(q) for q in qs}


def is_blacklisted_question(q: str, lang: str) -> bool:
    nq = _norm_q(q)
    return nq in blacklist(lang) or any(jaccard(q, b, 2) >= 0.5 for b in BLACKLIST_EXTRA.get(lang, []))


def copies_prompt(s: str, lang: str) -> bool:
    rules = set(_words(_rules(lang)))
    w = [x for x in _words(s) if len(x) >= 3]
    share = sum(x in rules for x in w) / len(w) if w else 0
    if (len(w) >= 4 and share >= 0.85) or (2 <= len(w) < 4 and share == 1):
        return True
    if _stem_ngrams(s) & _stem_ngrams(_rules(lang)):
        return True   # перефраз инструкции («соңғы санға дейін жеткізбе…»)
    w = _words(s)
    for ex in _example_lines(lang):
        ew = _words(ex)
        if jaccard(s, ex, 2) >= 0.3 or (len(w) >= 3 and w[:3] == ew[:3]):
            return True
    return False


# --------------------------------------------------------------------------
# Бессмыслица
# --------------------------------------------------------------------------
def has_action(s: str, lang: str) -> bool:
    stems = KZ_ACTION if lang == C.LANG_KZ else RU_ACTION
    return any(w.startswith(stems) for w in _words(s))


def task_overlap(s: str, task: str) -> bool:
    tw = {w[:5] for w in _words(task) if len(w) >= 4}
    return any(w[:5] in tw for w in _words(s) if len(w) >= 4) or bool(
        re.search(r"[A-Z][a-z]?\d|\d", s) and re.search(r"[A-Z][a-z]?\d|\d", task))


# --------------------------------------------------------------------------
# Проверка полей
# --------------------------------------------------------------------------
def copies_task(s: str, task: str) -> bool:
    if not task:
        return False
    w = [x for x in _words(s) if len(x) >= 3]
    tw = set(_words(task))
    return jaccard(s, task, 3) >= 0.5 or (len(w) >= 4 and sum(x in tw for x in w) / len(w) >= 0.9)


def field_reasons(text: str, key: str, lang: str, task: str = "", truncated: bool = False,
                  mode: str = "wrong") -> list[str]:
    r = []
    t = (text or "").strip()
    if not t:
        return ["empty"]
    lo, hi = LEN["step" if key == "step" else key]
    if len(t) < lo:
        r.append("too_short")
    if len(t) > hi:
        r.append("too_long")
    if truncated or t.endswith(("...", "…")) or _DANGLING.search(t):
        r.append("truncated")
    if _TAGS.search(" " + t) or _CARD_ECHO.search(t):
        r.append("format_tag")
    if _SPOILER.search(t):
        r.append("spoiler_phrase")
    if mode != "correct" and _CLAIM_OK.search(t):
        r.append("claims_correct")
    if key in ("diag", "step") and t.endswith("?"):
        r.append("is_question")
    if copies_task(t, task):
        r.append("task_copy")
    if not lang_ok(t, lang):
        r.append("lang")
    if copies_prompt(t, lang):
        r.append("prompt_copy")
    if key == "question":
        if not t.endswith("?"):
            r.append("no_qmark")
        if len(_words(t)) < 3:
            r.append("incomplete")
        if is_blacklisted_question(t, lang):
            r.append("blacklist")
    if key == "step" and not has_action(t, lang) and not task_overlap(t, task):
        r.append("nonsense")
    return r


@dataclass
class QualityResult:
    fields: dict
    broken: set = field(default_factory=set)
    reasons: dict = field(default_factory=dict)   # поле → [причины]


def check(fields: dict, lang: str, task: str = "", truncated_field: str | None = None,
          mode: str = "wrong") -> QualityResult:
    out = {"diag": fields.get("diag", ""), "steps": list(fields.get("steps", [])),
           "question": fields.get("question", "")}
    res = QualityResult(out)
    for key in ("diag", "question"):
        rs = field_reasons(out[key], key, lang, task, truncated_field == key, mode)
        if rs:
            res.broken.add(key)
            res.reasons[key] = rs
    steps, step_reasons = [], []
    n = len(out["steps"])
    for i, st in enumerate(out["steps"]):
        rs = field_reasons(st, "step", lang, task, truncated_field == "steps" and i == n - 1, mode)
        if any(jaccard(st, prev) >= 0.6 for prev in steps) or jaccard(st, out["diag"]) >= 0.6:
            rs.append("duplicate")
        if rs:
            step_reasons += rs
        else:
            steps.append(st)
    out["steps"] = steps
    if step_reasons:
        res.reasons["steps"] = step_reasons
    if len(steps) < C.MIN_STEPS:
        res.broken.add("steps")
    return res
