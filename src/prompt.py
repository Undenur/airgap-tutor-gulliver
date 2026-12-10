"""Сборка промпта. ВЕРНЫЙ ОТВЕТ СЮДА НЕ ПОПАДАЕТ — функция его даже не принимает.

Порядок (ради кэша префикса): статичная инструкция на языке записи (system)
→ (позже) один пример по предмету и языку → данные задачи + ответ ученика
+ карточка Криминалиста.
"""
from __future__ import annotations

from . import config as C
from .forensics import CONFIDENCE_TEXT, UNKNOWN, Card

PROMPT_MAX_TASK_CHARS = 1200
PROMPT_MAX_ANSWER_CHARS = 200

SUBJECT_NAMES = {
    C.LANG_RU: {C.SUBJ_MATH: "математика", C.SUBJ_PHYS: "физика", C.SUBJ_CHEM: "химия",
                C.SUBJ_CS: "информатика"},
    C.LANG_KZ: {C.SUBJ_MATH: "математика", C.SUBJ_PHYS: "физика", C.SUBJ_CHEM: "химия",
                C.SUBJ_CS: "информатика"},
}


def _system_ru(t: dict) -> str:
    d, st = t["diag"], t["step"]
    return (
        "Ты — репетитор. Тебе дают задачу, ответ ученика и подсказку анализа. "
        "Напиши, в чём именно ошибся ученик: одно-два коротких предложения по-русски, по существу этой задачи "
        "(какое действие, величина или правило перепутаны).\n"
        "Нельзя: называть правильный ответ, вычислять его, писать во сколько раз или на сколько ответ "
        "отличается, хвалить неверный ответ.\n"
        f"Формат: одна строка «{d}: …» — диагноз. Без формул и чисел."
    )


def _system_kz(t: dict) -> str:
    d, st = t["diag"], t["step"]
    return (
        "Сен — репетиторсың. Саған есеп, оқушының жауабы және талдау беріледі. "
        "Оқушы нақты неде қателескенін жаз: осы есептің мәні бойынша бір қысқа сөйлем, қазақша "
        "(қай амал, шама немесе ереже шатастырылған).\n"
        "Болмайды: дұрыс жауапты айту, оны есептеу, жауап неше есе немесе қаншаға өзгеше екенін жазу, "
        "қате жауапты дұрыс деу.\n"
        f"Пішім: бір «{d}: …» жолы — диагноз. Формуласыз және сансыз."
    )


def grammar(lang: str) -> str:
    """GBNF: одна строка диагноза (свой шаг модели — только при C.MODEL_STEP). После неё — конец."""
    t = C.TAGS[lang]
    (d0, d1), (s0, s1) = C.GRAMMAR_DIAG_CHARS, C.GRAMMAR_STEP_CHARS
    if lang == C.LANG_KZ:
        d1 = min(d1, 140)
    step = f' ("\\n" "{t["step"]}: " sx)?' if C.MODEL_STEP else ""
    return (
        f'root ::= "{t["diag"]}: " dg{step}\n'
        f'dg ::= ch{{{d0},{d1}}}\n'
        f'sx ::= ch{{{s0},{s1}}}\n'
        f'ch ::= [^{_BANNED}]\n'
    )


# Запрещённые символы в строках вывода: перевод строки, LaTeX-доллары, эмодзи/пиктограммы.
_BANNED = "\\n$\\\\\\u2600-\\u27BF\\U0001F000-\\U0001FAFF"


SYSTEM = {
    C.LANG_RU: _system_ru(C.TAGS[C.LANG_RU]),
    C.LANG_KZ: _system_kz(C.TAGS[C.LANG_KZ]),
}

# Один короткий пример на (предмет, язык): (задача, ответ ученика, анализ|None, ответ модели).
# Формулировки диагнозов намеренно НЕ похожи на шаблоны src/templates/*.yaml.
_EX = {
    (C.SUBJ_MATH, C.LANG_RU): ("Найдите периметр квадрата со стороной 5 см.", "25 см", None,
        "Ученик нашёл площадь: умножил сторону саму на себя, а для периметра стороны нужно сложить.",
        "Вспомни, сколько сторон у квадрата и что такое периметр."),
    (C.SUBJ_PHYS, C.LANG_RU): ("Тело массой 4 кг движется с ускорением 2 м/с². Найдите равнодействующую силу.", "2 Н", None,
        "Ученик разделил массу на ускорение, хотя по второму закону Ньютона их нужно перемножить.",
        "Запиши второй закон Ньютона и посмотри, каким действием связаны масса и ускорение."),
    (C.SUBJ_CHEM, C.LANG_RU): ("Какой газ выделяется при реакции цинка с соляной кислотой?", "кислород", None,
        "Ученик решил, что газ берётся из воды, но здесь металл вытесняет элемент из состава кислоты.",
        "Запиши, из каких элементов состоит соляная кислота."),
    (C.SUBJ_CS, C.LANG_RU): ("Сколько раз выполнится цикл for i in range(3, 8)?", "6", None,
        "Ученик посчитал, что правая граница диапазона тоже перебирается, а range её не включает.",
        "Перечисли значения i, которые реально получит цикл."),
    (C.SUBJ_MATH, C.LANG_KZ): ("Қабырғасы 5 см шаршының периметрін табыңыз.", "25 см", None,
        "Оқушы ауданды тапқан: қабырғаны өзіне көбейткен, ал периметр үшін қабырғаларды қосу керек.",
        "Шаршының неше қабырғасы бар екенін және периметр деген не екенін еске түсір."),
    (C.SUBJ_PHYS, C.LANG_KZ): ("Массасы 4 кг дене 2 м/с² үдеумен қозғалады. Тең әсерлі күшті табыңыз.", "2 Н", None,
        "Оқушы массаны үдеуге бөлген, ал Ньютонның екінші заңы бойынша оларды көбейту керек.",
        "Ньютонның екінші заңын жазып, масса мен үдеу қандай амалмен байланысатынын қара."),
    (C.SUBJ_CHEM, C.LANG_KZ): ("Мырыш тұз қышқылымен әрекеттескенде қандай газ бөлінеді?", "оттегі", None,
        "Оқушы газ судан шығады деп ойлаған, бірақ мұнда металл қышқылдың құрамындағы элементті ығыстырады.",
        "Тұз қышқылы қандай элементтерден тұратынын жаз."),
    (C.SUBJ_CS, C.LANG_KZ): ("for i in range(3, 8) циклі неше рет орындалады?", "6", None,
        "Оқушы аралықтың оң шекарасы да саналады деп ойлаған, бірақ range оны қамтымайды.",
        "Цикл шын мәнінде алатын i мәндерін ата."),
}


def _example_pair(subject: str, lang: str):
    ex = _EX.get((subject, lang)) or _EX.get((C.SUBJ_MATH, lang))
    task, ans, _, diag, step = ex
    L = LABELS[lang]
    user = "\n".join([f"{L['subject']}: {SUBJECT_NAMES[lang].get(subject, subject)}",
                      f"{L['task']}: {task}", f"{L['answer']}: {ans}"])
    t = C.TAGS[lang]
    if C.MODEL_STEP:
        return user, f"{t['diag']}: {diag}\n{t['step']}: {step}"
    if lang == C.LANG_KZ:
        diag = diag.split(",")[0].rstrip(":") + "."
    return user, f"{t['diag']}: {diag}"


def example_texts(lang: str) -> list[str]:
    """Тексты ответов из примеров (для проверки копирования в quality)."""
    return [x for (s, l), e in _EX.items() if l == lang for x in (e[3], e[4])]


FEWSHOT: dict[tuple[str, str], list[tuple[str, str]]] = {}

LABELS = {
    C.LANG_RU: {"subject": "Предмет", "task": "Задача", "answer": "Ответ ученика",
                "analysis": "Анализ ответа", "confidence": "уверенность",
                "hidden_correct": "верный (не повторяй его)", "empty": "нет ответа"},
    C.LANG_KZ: {"subject": "Пән", "task": "Есеп", "answer": "Оқушының жауабы",
                "analysis": "Жауапты талдау", "confidence": "сенімділік",
                "hidden_correct": "дұрыс (оны қайталама)", "empty": "жауап жоқ"},
}


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def user_message(task: str, student_answer: str, subject: str, lang: str, card: Card) -> str:
    L = LABELS[lang]
    if card.student_correct:
        ans = L["hidden_correct"]          # ответ ученика = эталон: в промпт не кладём
    elif not (student_answer or "").strip() or card.error_type == "empty":
        ans = L["empty"]
    else:
        ans = _clip(student_answer, PROMPT_MAX_ANSWER_CHARS)
    lines = [
        f"{L['subject']}: {SUBJECT_NAMES[lang].get(subject, subject)}",
        f"{L['task']}: {_clip(task, PROMPT_MAX_TASK_CHARS)}",
        f"{L['answer']}: {ans}",
    ]
    # карточку «тип не установлен» не показываем: информации ноль, а модель её копирует
    if card.confidence != UNKNOWN:
        conf = CONFIDENCE_TEXT[lang][card.confidence]
        lines.append(f"{L['analysis']}: {card.evidence_text(lang)} ({L['confidence']}: {conf})")
    return "\n".join(lines)


def build_messages(task: str, student_answer: str, subject: str, lang: str, card: Card) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM[lang]}]
    if C.PROMPT_WITH_EXAMPLE:
        u, a = _example_pair(subject, lang)
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_message(task, student_answer, subject, lang, card)})
    return msgs
