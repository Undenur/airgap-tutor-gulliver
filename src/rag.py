"""Поиск похожей задачи в открытом train.csv (RAG по эталонам репетитора организаторов).

Верный ответ сюда не попадает: на входе только условие, язык, предмет и вывод Криминалиста
«ответ ученика верен / неверен». По условию ищется ближайшая задача того же языка и предмета
(TF-IDF по символьным 4-граммам, числа заменены на 0) — это даёт тему. Внутри темы берётся тип
ошибки: если ученик неверен, а в теме один тип ошибки (так в 68 из 71 неверного ответа check.csv), —
он; при нескольких — самый частый, если его доля ≥ RAG_MIN_SHARE, иначе только общие для темы шаги.

Из эталонов (ref_diagnosis, ref_hints, ref_check) берутся только фразы, не привязанные к числам чужой
задачи: фраза без чисел и формул (текст о методе) или фраза с числами/формулами, одинаковая в ≥ 80% записей группы
(тема × язык × тип ошибки); химические формулы фразы должны быть в нашем условии. Всё, что вернул поиск,
дальше проходит тот же Файрвол и admit, что и остальные поля.
"""

from __future__ import annotations

import csv
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import config as C

TRAIN_PATH = os.environ.get("TUTOR_RAG_TRAIN", str(Path(C.ROOT) / "data" / "train.csv"))
MIN_SIM = float(os.environ.get("TUTOR_RAG_MIN_SIM", "0.5"))
MIN_SHARE = 0.7
ENABLED = os.environ.get("TUTOR_RAG", "1") == "1"

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def _grams(text: str) -> Counter:
    t = re.sub(r"\s+", " ", _NUM.sub("0", text.casefold()))
    return Counter(t[i:i + 4] for i in range(len(t) - 3))


_SUBSUP = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
_ELEMENTS = set("""H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br
Kr Rb Sr Ag Cd Sn Sb I Xe Cs Ba Pt Au Hg Pb Bi U""".split())
_FORMULA = re.compile(r"(?<![A-Za-z°])(?:[A-Z][a-z]?\d*)+(?![a-z])")
_SINGLE = {"H", "O", "N", "S", "F", "I"}          # однобуквенные символы, не путающиеся с величинами (V, P, C, K)
_MATHY = re.compile(r"[=^√∫\[\]]")


def _nums(text: str) -> set:
    """Числа текста; нижние/верхние индексы — тоже числа (H₂SO₄ → 2, 4)."""
    return {m.group(0).replace(",", ".") for m in _NUM.finditer(text.translate(_SUBSUP))}


def _formulas(text: str) -> set:
    """Химические формулы и символы элементов (≥ 2 знаков): H2SO4, Mg3N2, Cu, Al."""
    out = set()
    for m in _FORMULA.finditer(text.translate(_SUBSUP)):
        tok = m.group(0)
        syms = re.findall(r"[A-Z][a-z]?", tok)
        if syms and all(x in _ELEMENTS for x in syms) and (len(tok) >= 2 or tok in _SINGLE):
            out.add(tok)
    return out


@dataclass
class Hit:
    topic: str
    sim: float
    error_type: str               # "" — ученик верен
    diag: str = ""
    steps: list = field(default_factory=list)
    question: str = ""


class Index:
    def __init__(self, rows: list[dict], lang_of, subj_of):
        self.rows = rows
        self.lang_of, self.subj_of = lang_of, subj_of
        grams = [_grams(r["task"]) for r in rows]
        df = Counter()
        for g in grams:
            df.update(g.keys())
        self.n = len(rows)
        self.idf = {k: math.log(self.n / (1 + v)) for k, v in df.items()}
        self.vecs = [self._vec(g) for g in grams]
        self.by_ls = defaultdict(list)
        for i, r in enumerate(rows):
            self.by_ls[(lang_of(r), subj_of(r))].append(i)
        self.groups = defaultdict(list)       # (topic, lang, error_type) → строки
        self.types = defaultdict(Counter)     # (topic, lang) → Counter(error_type) по неверным
        for r in rows:
            et = "" if r.get("is_correct", "").strip().lower() == "true" else r.get("error_type", "").strip()
            self.groups[(r["topic"], lang_of(r), et)].append(r)
            if et:
                self.types[(r["topic"], lang_of(r))][et] += 1

    def _vec(self, g: Counter) -> dict:
        v = {k: c * self.idf.get(k, math.log(self.n)) for k, c in g.items()}
        n = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {k: x / n for k, x in v.items()}

    def type_votes(self, task: str, lang: str, subject: str, topic: str, k: int = 5) -> Counter:
        """Типы ошибок k ближайших (по условию) неверных задач темы, с весом-сходством."""
        q = self._vec(_grams(task))
        sims = []
        for i in self.by_ls.get((lang, subject), []):
            r = self.rows[i]
            if r["topic"] != topic or r.get("is_correct", "").strip().lower() == "true" or not r.get("error_type"):
                continue
            v = self.vecs[i]
            sims.append((sum(x * v.get(kk, 0.0) for kk, x in q.items()), r["error_type"].strip()))
        votes = Counter()
        for sim, et in sorted(sims, reverse=True)[:k]:
            votes[et] += sim
        return votes

    def nearest(self, task: str, lang: str, subject: str):
        q = self._vec(_grams(task))
        best, bi = -1.0, None
        for i in self.by_ls.get((lang, subject), []):
            v = self.vecs[i]
            s = sum(x * v.get(k, 0.0) for k, x in q.items())
            if s > best:
                best, bi = s, i
        return (self.rows[bi], best) if bi is not None else (None, 0.0)


_SPLIT = re.compile(r"\s\|\s")   # « | » — разделитель шагов; «|ΔH|» внутри формулы не режем


# числительные словами в диагнозе: «два адреса нельзя выдать» при ответе 8 даёт 6 одним вычитанием
_NUM_WORDS = re.compile(r"(?<!\w)(?:два|две|двух|три|трёх|четыре|пять|шесть|семь|восемь|девять|десять|сто|"
                        r"вдвое|втрое|дважды|екі|үш|төрт|бес|алты|жеті|сегіз|тоғыз|жүз)(?!\w)", re.I)


def _fits(text: str, kind: str, lang: str) -> bool:
    """Те же требования, что у admit: язык записи, без многоточий, вопрос с «?», шаг — фраза."""
    from .quality import lang_ok
    t = text.strip()
    if not t or "…" in t or "..." in t or not lang_ok(t, lang):
        return False
    if kind == "question":
        return t.endswith("?")
    if kind == "diag" and _NUM_WORDS.search(t):
        return False
    if kind == "step":
        return len(t) >= 8 and len(t.split()) >= 3
    return len(t) >= 10


def _accept(text: str, count: int, total: int, task_nums: set, task_formulas: set | None = None) -> bool:
    text = text.strip()
    if not text:
        return False
    if task_formulas is not None and not _formulas(text) <= task_formulas:
        return False                     # вещество из чужой задачи (H₂SO₄ при HCl) — не берём, даже если текст типовой
    if not _nums(text) and not _MATHY.search(text):
        return True                      # без чисел и выражений — текст о методе
    # с числами — только если текст одинаков почти во всех задачах группы (числа не из условия, а из метода:
    # «÷ 8», «T = 2π·√(m/k)»); иначе это данные чужой задачи («верхний предел 4», «e^(2x)», «10 Ом»)
    if not _nums(text):   # выражение без чисел: одинаково во всей группе — формула метода (pH = −lg[H⁺])
        return count >= 2 and count >= 0.8 * total
    return count >= 4 and count >= 0.8 * total   # «dv = e^(x) dx», «верхний предел 4» чужой задачи не пройдут


def _pick_text(rows: list[dict], col: str, task_nums: set, kind: str, lang: str, tf: set | None = None) -> str:
    cnt = Counter(r.get(col, "").strip() for r in rows)
    for text, c in cnt.most_common():
        if _accept(text, c, len(rows), task_nums, tf) and _fits(text, kind, lang):
            return text
    return ""


def _pick_steps(rows: list[dict], task_nums: set, lang: str,
                common_with: list[list[dict]] | None = None, tf: set | None = None) -> list[str]:
    split = lambda r: [s.strip() for s in _SPLIT.split(r.get("ref_hints", "")) if s.strip()]
    cnt = Counter(s for r in rows for s in set(split(r)))
    for r in rows:
        ok = [s for s in split(r) if _accept(s, cnt[s], len(rows), task_nums, tf) and _fits(s, "step", lang)]
        if common_with:   # несколько типов ошибки: только шаги, общие для всех групп темы
            ok = [s for s in ok if all(any(s in split(x) for x in g) for g in common_with)]
        ok = [x for x in ok if not any(y != x and y.startswith(x) for y in ok)]   # «А» и «А: проверь…»
        if len(ok) >= 2:
            return ok[:4]
    return []


def _topic_steps(rows: list[dict], lang: str, tf: set | None) -> list[str]:
    """Самые частые в теме шаги без чисел (о методе), в порядке первого появления."""
    cnt, order = Counter(), {}
    for r in rows:
        for i, x in enumerate(x.strip() for x in _SPLIT.split(r.get("ref_hints", "")) if x.strip()):
            cnt[x] += 1
            order.setdefault(x, (i, len(order)))
    ok = [x for x, c in cnt.most_common() if c >= 2 and not _nums(x) and not _MATHY.search(x)
          and (tf is None or _formulas(x) <= tf) and _fits(x, "step", lang)][:3]
    return sorted(ok, key=lambda x: order[x]) if len(ok) >= 2 else []


_INDEX: Index | None = None
_LOADED = False


def _load() -> Index | None:
    global _INDEX, _LOADED
    if _LOADED:
        return _INDEX
    _LOADED = True
    if not ENABLED or not os.path.isfile(TRAIN_PATH):
        return None
    from .pipeline import map_subject, record_lang
    with open(TRAIN_PATH, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("task") and r.get("topic") and r.get("ref_diagnosis") and r.get("ref_hints")]
    if not rows:
        return None
    lang_of = lambda r: record_lang({C.COL_LANG: r.get("language", ""), C.COL_TASK: r["task"]})
    subj_of = lambda r: map_subject(r.get("subject"))
    _INDEX = Index(rows, lang_of, subj_of)
    return _INDEX


def lookup(task: str, lang: str, subject: str, student_correct: bool) -> Hit | None:
    """Поля из эталонов похожей задачи или None (похожей нет — работает обычный пайплайн)."""
    idx = _load()
    if idx is None or not task.strip():
        return None
    row, sim = idx.nearest(task, lang, subject)
    if row is None or sim < MIN_SIM:
        return None
    topic = row["topic"]
    task_nums = _nums(task)
    tf = _formulas(task) if subject == C.SUBJ_CHEM else None
    if student_correct:
        et, rows, common = "", idx.groups.get((topic, lang, ""), []), None
    else:
        types = idx.types.get((topic, lang), Counter())
        if len(types) > 1:   # несколько типов в теме: голосуют ближайшие по условию задачи (вариант задачи)
            types = idx.type_votes(task, lang, subject, topic) or types
        # тип ошибки, чьи эталоны говорят о другом веществе, к этой задаче не относится (H₂SO₄ при HCl)
        valid = Counter({t: c for t, c in types.items()
                         if _pick_text(idx.groups[(topic, lang, t)], "ref_diagnosis", task_nums, "diag", lang, tf)})
        if not valid:
            return None
        et, c = valid.most_common(1)[0]
        rows, common = idx.groups[(topic, lang, et)], None
        if c < MIN_SHARE * sum(valid.values()):
            et = "?"
            common = [idx.groups[(topic, lang, t)] for t in valid]
    if not rows:
        return None
    hit = Hit(topic=topic, sim=sim, error_type=et)
    if et != "?":
        hit.diag = _pick_text(rows, "ref_diagnosis", task_nums, "diag", lang, tf)
        hit.question = _pick_text(rows, "ref_check", task_nums, "question", lang, tf)
    hit.steps = _pick_steps(rows, task_nums, lang, common, tf)
    if len(hit.steps) < 2:
        # своих шагов группы не хватило (числа чужих задач): шаги о методе из всей темы этого языка
        topic_rows = [r for (tp, lg, _), g in idx.groups.items() if tp == topic and lg == lang for r in g]
        hit.steps = _topic_steps(topic_rows, lang, tf)
    st = [x.rstrip(" .") for x in hit.steps]
    hit.steps = [x for x, k in zip(hit.steps, st) if not any(y != k and y.startswith(k) for y in st)]
    if len(hit.steps) < 2:
        hit.steps = []
    if not (hit.diag or hit.steps):
        return None
    return hit
