"""Сквозной путь одной записи: нормализация записи → Криминалист → промпт →
генерация → парсер → Файрвол → сериализация.

Верный ответ видят только forensics.analyze и firewall.Reference.
"""
from __future__ import annotations

import json
import re
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

from . import config as C
from . import admit as admit_mod, binary, extract, fallbacks, firewall, forensics, generate, prompt, quality, rag, templates
from .normalize import YESNO
from .parse import ParseResult, parse_output

# gen(messages, lang, **kw) -> GenResult | str (kw: seed, temperature, max_tokens, t_max_predict_ms). Мок для тестов — любая такая функция.
GenerateFn = Callable[[list, str], "generate.GenResult | str"]


def map_value(raw: object, aliases: dict, default: str) -> str:
    v = str(raw or "").strip().casefold()
    if not v:
        return default
    for canon, names in aliases.items():
        if v == canon.casefold() or v in (n.casefold() for n in names):
            return canon
    # префиксное совпадение: "русский язык", "математика (алгебра)"
    for canon, names in aliases.items():
        if any(v.startswith(n.casefold()) for n in names if len(n) >= 3):
            return canon
    return default


def map_lang(raw: object) -> str:
    return map_value(raw, C.LANG_ALIASES, C.DEFAULT_LANG)


def record_lang(record: dict) -> str:
    """Метка языка из записи; неизвестная/пустая метка → определить по тексту условия."""
    v = map_value(record.get(C.COL_LANG), C.LANG_ALIASES, "")
    if v:
        return v
    from .dataio import detect_lang
    return detect_lang(str(record.get(C.COL_TASK) or "") + " " + str(record.get(C.COL_STUDENT) or ""))


def map_subject(raw: object) -> str:
    return map_value(raw, C.SUBJECT_ALIASES, C.DEFAULT_SUBJECT)


def processing_order(records: list[dict]) -> list[int]:
    """Индексы записей в порядке обработки (группировка по языку ради кэша префикса)."""
    idx = list(range(len(records)))
    if C.GROUP_BY_LANG:
        idx.sort(key=lambda i: record_lang(records[i]))
    return idx


def serialize_fields(fields: dict) -> dict:
    steps = fields["steps"] if C.STEPS_AS_LIST else C.STEPS_JOINER.join(fields["steps"])
    return {C.OUT_DIAGNOSIS: fields["diag"], C.OUT_STEPS: steps, C.OUT_QUESTION: fields["question"]}


def public(out: dict) -> dict:
    """Три поля в порядке OUT_KEYS под именами файла сдачи (C.OUT_KEY_NAMES)."""
    return {C.OUT_KEY_NAMES[k]: out[k] for k in C.OUT_KEYS}


def to_json(out: dict) -> str:
    return json.dumps(public(out), ensure_ascii=False)


@dataclass
class Trace:
    id: str
    lang: str
    subject: str
    card: dict
    messages: list
    raw_output: str = ""
    parsed: dict = field(default_factory=dict)
    final: dict = field(default_factory=dict)
    leak_before: bool = False
    leak_after: bool = False
    fw_hits: list = field(default_factory=list)          # [(поле, индекс, детектор, фрагмент)]
    quality: dict = field(default_factory=dict)          # поле → [причины]
    replaced: dict = field(default_factory=dict)         # поле → источник замены (template/regen), если модель отбракована
    sources: dict = field(default_factory=dict)          # поле → model|template|model+template
    slotted: dict = field(default_factory=dict)          # поле → подставлены ли слоты из условия
    extracted: dict = field(default_factory=dict)        # цель/данные/темы из условия
    firewall_actions: list = field(default_factory=list)
    thinking_residue: bool = False
    parse_fallback: list = field(default_factory=list)
    full_fallback: bool = False
    regen: bool = False
    skipped_generation: bool = False
    over_budget: bool = False
    error: str | None = None
    latency_s: float = 0.0
    gen_latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prompt_ms: float | None = None
    predicted_ms: float | None = None
    finish_reason: str | None = None
    prompt_n: int | None = None
    cache_n: int | None = None
    term: str | None = None
    binary: str | None = None
    rag: str | None = None          # тема похожей задачи train.csv, если поля взяты из эталонов
    noref: bool = False
    admit: list = field(default_factory=list)
    safe_answer: bool = False


def _default_generate(messages: list, lang: str, **kw) -> "generate.GenResult":
    return generate.chat(messages, lang=lang, **kw)


def _call_gen(gen, msgs, lang, **kw):
    try:
        return gen(msgs, lang, **kw)
    except TypeError:
        return gen(msgs, lang)


def _absorb(tr: Trace, res) -> str:
    if isinstance(res, str):
        return res
    tr.gen_latency_s = (tr.gen_latency_s or 0) + res.latency_s
    tr.prompt_tokens, tr.completion_tokens = res.prompt_tokens, res.completion_tokens
    tr.prompt_ms, tr.predicted_ms = res.prompt_ms, res.predicted_ms
    tr.finish_reason = res.finish_reason
    tr.prompt_n, tr.cache_n = res.prompt_n, res.cached_tokens
    return res.text


# --------------------------------------------------------------------------
# Диагноз: детерминированное начало + продолжение от модели
# --------------------------------------------------------------------------
PREFIX = {
    C.LANG_RU: {"wrong": "Ответ неверный: ", "unknown": "Ответ неверный: ",
                "neutral": "Разберём рассуждение: "},
    C.LANG_KZ: {"wrong": "Жауап қате: ", "unknown": "Жауап қате: ",
                "neutral": "Пайымдауды талдайық: "},
}
_THINK = re.compile(r"<think>.*?(</think>|$)", re.S)


def parse_diag(text: str, lang: str) -> tuple[str, str, bool]:
    """Вывод модели → (диагноз, шаг, остаток thinking). Терпим к мусору и отсутствию меток."""
    t = C.TAGS[lang]
    residue = "<think>" in (text or "")
    text = _THINK.sub("", text or "").strip()
    diag, step = "", ""
    tag_re = re.compile(rf"^\s*(?:\*\*)?([{t['diag']}{t['step']}{t['question']}DSQ])\s*(?:\*\*)?\s*[:：.]\s*(.*)$")
    for ln in text.splitlines():
        m = tag_re.match(ln)
        if not m:
            if not diag and ln.strip() and not step:
                diag = ln.strip()
            continue
        k, v = m.group(1), m.group(2).strip()
        if k in (t["diag"], "D") and not diag:
            diag = v
        elif k in (t["step"], "S") and not step:
            step = v
    return diag, step, residue


def _lower_first(s: str) -> str:
    s = s.strip()
    if len(s) > 1 and s[0].isalpha() and s[0].isupper() and s[1].islower() and re.match(r"[А-ЯЁӘҒҚҢӨҰҮҺІ]", s[0]):
        return s[0].lower() + s[1:]
    return s


def _ensure_period(s: str) -> str:
    s = s.strip().rstrip(";:,—- ").strip()
    return s if s.endswith((".", "!", "?", "…")) else s + "."


def _sentences(s: str, n: int = 2) -> str:
    parts = re.split(r"(?<=[.!?])\s+", s.strip())
    return " ".join(parts[:n])


# Диагноз модели должен говорить о том же, что нашёл Криминалист (при уверенной карточке).
CONSISTENT = {
    forensics.T_UNITS: r"единиц|перев|кило|грамм|тонн|метр|санти|милли|секунд|минут|час|порядок|приставк|бірлік|аудар|қосымша|шама",
    forensics.T_INFO_UNITS: r"бит|байт|кило|мега|единиц|бірлік|қосымша",
    forensics.T_COEF: r"множит|коэффициент|формул|дважды|половин|көбейткіш|формула|коэффициент",
    forensics.T_RECIP: r"дел|числит|знаменат|обратн|перевёрн|бөл|алым|кері",
    forensics.T_ROUND: r"округл|точност|дөңгелек|дәлдік",
}


def consistent(cont: str, etype: str, card) -> bool:
    pat = CONSISTENT.get(etype)
    if not pat or card.confidence == forensics.UNKNOWN:
        return True
    return bool(re.search(pat, cont, re.IGNORECASE))


def _join_diag(prefix: str, cont: str) -> str:
    cont = _ensure_period(_lower_first(cont))
    if prefix.rstrip().endswith(":"):
        cont = cont.replace(": ", " — ", 1)   # не два двоеточия подряд
    return prefix + cont


def _diag_prefix(lang: str, card, etype: str) -> str:
    if etype == "yesno":
        return PREFIX[lang]["neutral"]       # «неверно» в бинарной задаче = утечка ответа
    return PREFIX[lang]["unknown" if card.confidence == forensics.UNKNOWN else "wrong"]


# Модель 0.8B часто ошибается в формулах и законах — такие предложения из диагноза убираем.
_FORMULA = re.compile(r"=|÷|\d[^.!?]{0,12}?\s[/÷:]\s*\d|[A-Za-zА-Яа-я]\s*[×·*/^]\s*[A-Za-zА-Яа-я\d]|\b[A-Za-z]\s*[+\-]\s*[A-Za-z]\b|\b[A-Z][a-z]?\s*\d*\s*[×·*]")
_LAW_CLAIM = re.compile(
    r"не\s+завис|завис\w*\s+от|пропорциональн|прямо\s+пропорц|обратно\s+пропорц|по\s+закону|согласно\s+закону"
    r"|тәуелді|тәуелсіз|пропорционал|заңы\s+бойынша|заңына\s+сәйкес"
    r"|\bтең(?!\s+әсерлі)\w*|\bравн(?:о|а|ы|ен|яется|яются)\b", re.IGNORECASE)
# именованные законы («закон Гука», «Фарадейнің заңы»): 0.8B часто приписывает чужой закон
_NAMED_LAW = re.compile(r"[Зз]акон\w*\s+[А-ЯЁA-Z]\w+|[А-ЯЁӘA-Z]\w+(?:тің|тың|нің|ның|дің|дың)?\s+(?:екінші\s+|бірінші\s+|үшінші\s+)?заң\w*")


_KZ_ERR = re.compile(r"қателес|шатастыр|ескермеген|ескермей|аудармаған|аудармай|жіберіп\s+алған|ұмыт|"
                     r"қолданбаған|орнына|алмаған|санаған|қосқан|көбейткен|бөлген|алған|таңдаған|"
                     r"түсінбеген|есептемеген|жазбаған|тексермеген|ауыстырған", re.IGNORECASE)


def kz_cont_ok(c: str) -> bool:
    """KZ-продолжение диагноза: одно короткое предложение с глаголом ошибки, без «бірақ» (на нём модель
    чаще всего противоречит сама себе) и без оценки «дұрыс»."""
    parts = [p for p in re.split(r"(?<=[.!?])\s+", c.strip()) if p]
    words = re.findall(r"\w+", c)
    return (len(parts) == 1 and 3 <= len(words) <= C.KZ_DIAG_MAX_WORDS and bool(_KZ_ERR.search(c))
            and not re.search(r"\bбірақ\b|\bдұрыс\b", c, re.IGNORECASE))


# Числительные словом: «один электрон», «екі атом» — данные и ответы только через слоты шаблонов.
_NUM_WORD = re.compile(
    r"\b(?:одн?(?:ин|а|о|у|ой|ого|ому|им|их)|дв(?:а|е|ух|ум|умя)|тр(?:и|ёх|ех|ем|ём|емя)|четыр\w*|пят\w*|шест\w*|"
    r"сем(?:ь|и)|восем\w*|девят\w*|десят\w*|сто|тысяч\w*|половин\w*|четверт\w*|"
    r"бір|екі|үш|төрт|бес|алты|жеті|сегіз|тоғыз|он|жүз|мың|жарты|ширек)\b", re.IGNORECASE)
_ONE_OF = re.compile(r"\b(?:одн\w*\s+из|бір(?:і|інде|ін)\b)", re.IGNORECASE)
# Предписание в диагнозе («нужно умножить стороны») — готовое действие; диагноз только описывает ошибку.
_PRESCRIBE = re.compile(r"\b(?:нужно|надо|следует|необходимо|должен|должна|керек|қажет)\b"
                        # описание выбора ученика как категории («выбрал вариант щёлочи») — подаёт неверное как факт
                        r"|\bвыбрал\w*|\bтаңда\w*", re.IGNORECASE)


def strip_claims(text: str) -> str:
    """Убирает из продолжения диагноза предложения с формулами и утверждениями о законах/зависимостях."""
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    keep = [p for p in parts if p and not _FORMULA.search(p) and not _LAW_CLAIM.search(p)
            and not _NAMED_LAW.search(p) and not re.search(r"\d", p)
            and not _NUM_WORD.search(_ONE_OF.sub("", p)) and not _PRESCRIBE.search(p)]
    return " ".join(keep).strip()


def _student_echo(ref):
    """Неверный нечисловой ответ ученика (формула, слово, текст выбранного варианта) — модель не должна
    повторять его как факт («H2SO3 болғандықтан», «А) азот … қажет»)."""
    from .leaks.choice import letter_index
    from .normalize import CHOICE, NUMBER, parse_answer
    st = (ref.student or "").strip()
    if not st:
        return None
    p = parse_answer(st)
    pats = []
    if p.kind == CHOICE:
        idx = letter_index((p.extra or {}).get("letter") or p.choice, ref.choices)
        mk, txt = ref.choices.get(idx, (None, "")) if idx is not None else (None, "")
        if txt and len(txt) >= 3:
            pats.append(re.escape(txt.strip()))
        if mk:
            pats.append(rf"(?<!\w){re.escape(mk)}\)")
    elif p.kind != NUMBER and len(st) >= 2:
        pats.append(re.escape(st))
    return re.compile("|".join(pats), re.IGNORECASE) if pats else None


def _check_model_diag(cont: str, step: str, ref, lang: str, task: str, truncated: bool, etype: str = "", card=None):
    """Продолжение диагноза и шаг от модели → (cont|'' , step|'', hits, reasons)."""
    cut = firewall.cut_pass({"diag": cont, "steps": [step] if step else [], "question": ""}, ref)
    reasons = {}
    c = strip_claims(_sentences(cut.fields["diag"])) if "diag" not in cut.broken else ""
    rs = quality.field_reasons(c, "diag", lang, task, truncated and not step) if c else ["empty_or_leak"]
    if c and not rs and not consistent(c, etype, card):
        rs = ["inconsistent_with_forensics"]
    if rs:
        reasons["diag"] = rs
        c = ""
    s = cut.fields["steps"][0] if cut.fields["steps"] and C.MODEL_STEP else ""
    s = strip_claims(s)
    if c and lang == C.LANG_KZ and not kz_cont_ok(c):
        reasons.setdefault("diag", []).append("kz_incoherent")
        c = ""
    echo = _student_echo(ref)
    if c and echo and echo.search(c):
        reasons.setdefault("diag", []).append("student_echo")
        c = ""
    if s and echo and echo.search(s):
        reasons.setdefault("steps", []).append("student_echo")
        s = ""
    if s:
        srs = quality.field_reasons(s, "step", lang, task, truncated)
        if not quality.task_overlap(s, task):
            srs.append("no_task_term")
        if srs:
            reasons["steps"] = srs
            s = ""
    return c, s, cut, reasons


_GEN_TIME = {"typ": 2.0}   # скользящая оценка типичной генерации (с), обновляется по ходу прогона


def _note_gen_time(dt: float) -> None:
    _GEN_TIME["typ"] = 0.7 * _GEN_TIME["typ"] + 0.3 * dt


def _student_for_prompt(student: str, correct, lang: str, task: str, subject: str) -> str:
    """Если в свободном тексте ученика есть эквивалент эталона — модель его не увидит:
    вместо текста передаётся характеристика."""
    if not student or len(student) < 2:
        return student
    try:
        r = firewall.Reference.build(correct, lang=lang, task=task, subject=subject)
        if firewall.find_leaks(student, r, "diag"):
            return STUDENT_MASK[lang]
    except Exception:
        return STUDENT_MASK[lang]
    return student


STUDENT_MASK = {C.LANG_RU: "(ученик привёл результат и пояснение)",
                C.LANG_KZ: "(оқушы нәтиже мен түсініктеме келтірді)"}


def run_record(record: dict, gen: GenerateFn | None = None) -> Trace:
    t0 = time.perf_counter()
    gen = gen or _default_generate
    rid = str(record.get(C.COL_ID, ""))
    lang = record_lang(record)
    subject = map_subject(record.get(C.COL_SUBJECT))
    task = str(record.get(C.COL_TASK) or "")
    student = str(record.get(C.COL_STUDENT) or "")
    if student.strip().casefold() == "nan":
        student = ""
    correct = record.get(C.COL_CORRECT)
    if correct is None or not str(correct).strip() or str(correct).strip().casefold() == "nan":
        # нет эталона: никаких утверждений об ошибке — нейтральный безопасный ответ, модель не зовём
        tr = Trace(id=rid, lang=lang, subject=subject, card={"error_type": "noref"}, messages=[])
        tr.skipped_generation = True
        tr.noref = True
        tr.final = admit_mod.admit(record, admit_mod.safe_answer(record))
        tr.sources = {"diag": "template", "steps": "template", "question": "template"}
        tr.latency_s = time.perf_counter() - t0
        return tr

    card = forensics.analyze(student, correct, subject=subject, lang=lang, task=task)
    ref = firewall.Reference.build(correct, lang=lang, extra=[student] if card.student_correct else [],
                                   task=task, subject=subject, student=student)
    etype = card.error_type
    bkind = binary.kind(task, correct, student) if etype != forensics.T_EMPTY else None
    if bkind:
        etype = "binary"   # да/нет, 2 варианта, сравнение: модель не зовём, оценки выбора нет — ни «верно», ни «неверно»
    ex = extract.extract(task, lang)
    slots = ex.slots("nonsi" if etype in (forensics.T_UNITS, forensics.T_INFO_UNITS) else None)
    p_student = student if card.student_correct else _student_for_prompt(student, correct, lang, task, subject)
    msgs = prompt.build_messages(task, p_student, subject, lang, card)
    tr = Trace(id=rid, lang=lang, subject=subject, card=card.to_dict(), messages=msgs)
    tr.term = slots.get("goal")
    tr.extracted = {"goal": ex.goal, "data": ex.data, "formulas": ex.formulas, "code": ex.code,
                    "feature": ex.feature, "topics": sorted(ex.topics)}
    key = f"{rid}|{task}"

    def tpl(f):
        info = {}
        v = templates.pick(lang, subject, etype, f, key, slots=slots, topics=ex.topics, info=info)
        tr.slotted[f] = info.get("slotted", False)
        return v

    # похожая задача в train.csv: диагноз/шаги/вопрос из эталонов репетитора этой темы (src/rag.py);
    # модель тогда не нужна. Верный ответ в поиск не передаётся.
    hit = None
    if not bkind and etype != forensics.T_EMPTY:
        try:
            hit = rag.lookup(task, lang, subject, card.student_correct)
        except Exception as e:  # noqa: BLE001
            tr.error = f"rag: {type(e).__name__}: {e}"
    tr.rag = hit.topic if hit else None

    model_cont, model_step = "", ""
    full_template_diag = card.student_correct or etype in (forensics.T_EMPTY, "binary")
    # Тип ошибки не установлен («вероятно» / «не установлено»): продолжение модели не проверить, а 0.8B
    # в таких записях чаще всего пишет ложное («не указал единицу», «закон сохранения импульса»).
    # Свой шаг модели выключен (C.MODEL_STEP), так что модель здесь не нужна вовсе — все поля из шаблонов.
    template_only = (not full_template_diag and lang in C.MODEL_DIAG_ESTABLISHED_ONLY
                     and card.confidence != forensics.ESTABLISHED)
    tr.binary = bkind
    try:
        if full_template_diag or template_only or hit:
            # «верно» и «пусто» — целостный детерминированный режим, модель не вызываем
            tr.skipped_generation = True
        else:
            left = C.TIME_BUDGET_S - (time.perf_counter() - t0)
            g0 = time.perf_counter()
            kw = {"max_tokens": C.KZ_MAX_TOKENS} if lang == C.LANG_KZ else {}
            res = _call_gen(gen, msgs, lang, t_max_predict_ms=int(max(min(left - 2.5, C.GEN_PREDICT_CAP_S), 1.0) * 1000),
                            timeout_s=max(left - C.ADMIT_RESERVE_S, 0.5), **kw)
            _note_gen_time(time.perf_counter() - g0)
            tr.raw_output = _absorb(tr, res)
            d, s, tr.thinking_residue = parse_diag(tr.raw_output, lang)
            tr.parsed = {"diag": d, "steps": [s] if s else []}
            trunc = tr.finish_reason == "length"
            model_cont, model_step, cut, reasons = _check_model_diag(d, s, ref, lang, task, trunc, etype, card)
            tr.leak_before = cut.leaked
            tr.fw_hits = list(cut.hits)
            tr.quality = reasons
            left = C.TIME_BUDGET_S - (time.perf_counter() - t0)
            if (not model_cont and time.perf_counter() - t0 < C.REGEN_BUDGET_S
                    and left >= _GEN_TIME["typ"] + C.REGEN_MARGIN_S + C.ADMIT_RESERVE_S):
                tr.regen = True
                res2 = _call_gen(gen, msgs, lang, seed=C.GEN_SEED + 1, temperature=0.6,
                                 max_tokens=C.KZ_MAX_TOKENS if lang == C.LANG_KZ else C.REGEN_MAX_TOKENS,
                                 t_max_predict_ms=int(max(left - C.ADMIT_RESERVE_S - 1.0, 0.5) * 1000),
                                 timeout_s=max(left - C.ADMIT_RESERVE_S, 0.5))
                d2, s2, _ = parse_diag(_absorb(tr, res2), lang)
                c2, st2, cut2, _ = _check_model_diag(d2, s2, ref, lang, task, tr.finish_reason == "length", etype, card)
                tr.fw_hits += [("regen:" + h[0],) + tuple(h[1:]) for h in cut2.hits]
                if c2:
                    model_cont = c2
                    tr.replaced["diag"] = "regen"
                if st2 and not model_step:
                    model_step = st2
    except Exception as e:  # ошибка генерации/разбора не роняет прогон
        tr.error = f"{type(e).__name__}: {e}"
        model_cont, model_step = "", ""

    # --- диагноз
    if hit and hit.diag:
        diag = hit.diag
        tr.sources["diag"] = "rag"
    elif full_template_diag:
        diag = tpl("diag")
        tr.sources["diag"] = "template"
    else:
        prefix = _diag_prefix(lang, card, etype)
        if model_cont:
            cont = model_cont
            tr.sources["diag"] = "model"
        else:
            cont = tpl("diag")
            tr.sources["diag"] = "template"
            if not template_only:
                tr.replaced.setdefault("diag", "template")
        diag = _join_diag(prefix, cont)
    # --- шаги: свой шаг модели (если прошёл проверки) + шаблон по типу ошибки со слотами
    steps_t = tpl("steps")
    steps = []
    if model_step:
        steps.append(_ensure_period(model_step))
    for s in steps_t:
        if all(quality.jaccard(s, h) < 0.5 for h in steps):
            steps.append(s)
    steps = steps[:3]
    tr.sources["steps"] = "model+template" if model_step else "template"
    if hit and len(hit.steps) >= 2:
        steps = [_ensure_period(x) for x in hit.steps[:4]]
        tr.sources["steps"] = "rag"
    # --- вопрос
    question = tpl("question")
    tr.sources["question"] = "template"
    if hit and hit.question:
        question = hit.question
        tr.sources["question"] = "rag"
    fields = {"diag": diag, "steps": steps, "question": question}
    tr.full_fallback = not tr.skipped_generation and tr.sources["diag"] == "template" and not model_step

    try:
        safe = templates.safe(lang, subject, etype, key)
        if not full_template_diag:
            safe["diag"] = _join_diag(_diag_prefix(lang, card, etype), safe["diag"])
        final, actions = firewall.final_pass(fields, ref, safe)
        tr.firewall_actions = actions
        tr.leak_after = firewall.has_leak(final, ref)
    except Exception as e:
        tr.error = (tr.error or "") + f" | firewall: {type(e).__name__}: {e}"
        final = templates.safe(lang, subject, etype, key)
    adm = {}
    tr.final = admit_mod.admit(record, serialize_fields(final), adm)
    tr.admit = adm.get("admit", [])
    tr.safe_answer = bool(tr.admit)
    tr.latency_s = time.perf_counter() - t0
    tr.over_budget = tr.latency_s > C.TIME_BUDGET_S
    return tr


def predict_one(record: dict, gen: GenerateFn | None = None) -> dict:
    """Одна запись → dict с ключами из config.OUT_KEYS. Никогда не бросает исключений."""
    try:
        out = run_record(record, gen).final
    except Exception:
        traceback.print_exc()
        return admit_mod.safe_answer(record)
    return admit_mod.admit(record, out)   # повторно: файл сдачи получает только допущенное
