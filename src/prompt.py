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
    d, st, q = t["diag"], t["step"], t["question"]
    return (
        "Ты — репетитор по школьным предметам. Объясни ученику, где он ошибся, "
        "и дай шаги, чтобы он решил задачу сам.\n"
        "Правила: не называй правильный ответ, не доводи вычисления до итогового числа, "
        "не пересказывай условие. Пиши по-русски, коротко.\n"
        f"Формат: строка {d} — диагноз ошибки (одно предложение); "
        f"2–4 строки {st} — шаги к решению; строка {q} — один проверочный вопрос.\n"
        "Если ответ ученика верный — подтверди это, не повторяя ответ, "
        "а в шагах покажи, как проверить решение."
        + ("\nПример:\n"
        f"{d}: Ученик сложил величины, хотя по условию их нужно перемножить.\n"
        f"{st}: Определи, что дано и что нужно найти.\n"
        f"{st}: Запиши формулу, которая связывает эти величины.\n"
        f"{st}: Подставь данные и вычисли сам, следя за единицами.\n"
        f"{q}: Какое действие нужно выполнить с данными величинами?" if C.PROMPT_WITH_EXAMPLE else "")
    )


def _system_kz(t: dict) -> str:
    d, st, q = t["diag"], t["step"], t["question"]
    return (
        "Сен — мектеп пәндері бойынша репетиторсың. Оқушыға қай жерде қателескенін түсіндір "
        "және есепті өзі шығаруы үшін қадамдар бер.\n"
        "Ережелер: дұрыс жауапты айтпа, есептеуді соңғы санға дейін жеткізбе, "
        "шартты қайталама. Қазақша, қысқа жаз.\n"
        f"Пішім: {d} жолы — қатенің диагнозы (бір сөйлем); "
        f"2–4 {st} жолы — шешу қадамдары; {q} жолы — бір тексеру сұрағы.\n"
        "Егер оқушының жауабы дұрыс болса — мұны раста, бірақ жауапты қайталама, "
        "ал қадамдарда шешуді қалай тексеруге болатынын көрсет."
        + ("\nМысал:\n"
        f"{d}: Оқушы шамаларды қосқан, ал шарт бойынша оларды көбейту керек.\n"
        f"{st}: Не берілгенін және нені табу керегін анықта.\n"
        f"{st}: Осы шамаларды байланыстыратын формуланы жаз.\n"
        f"{st}: Деректерді қойып, өлшем бірліктерін қадағалап, өзің есепте.\n"
        f"{q}: Берілген шамалармен қандай амал орындау керек?" if C.PROMPT_WITH_EXAMPLE else "")
    )


def grammar(lang: str) -> str:
    """GBNF: ровно Д, MIN..GRAMMAR_MAX_STEPS шагов, вопрос с «?». После вопроса — конец."""
    t = C.TAGS[lang]
    n_opt = max(0, C.GRAMMAR_MAX_STEPS - C.MIN_STEPS)
    steps = " ".join(["st"] * C.MIN_STEPS + ["st?"] * n_opt)
    (d0, d1), (s0, s1), (q0, q1) = C.GRAMMAR_DIAG_CHARS, C.GRAMMAR_STEP_CHARS, C.GRAMMAR_QUESTION_CHARS
    return (
        f'root ::= "{t["diag"]}: " dg "\\n" {steps} "{t["question"]}: " qs\n'
        f'st ::= "{t["step"]}: " sx "\\n"\n'
        f'dg ::= ch{{{d0},{d1}}}\n'
        f'sx ::= ch{{{s0},{s1}}}\n'
        f'qs ::= qc{{{q0},{q1}}} "?"\n'
        f'ch ::= [^{_BANNED}]\n'
        f'qc ::= [^?{_BANNED}]\n'
    )


# Запрещённые символы в строках вывода: перевод строки, LaTeX-доллары, эмодзи/пиктограммы.
_BANNED = "\\n$\\\\\\u2600-\\u27BF\\U0001F000-\\U0001FAFF"


SYSTEM = {
    C.LANG_RU: _system_ru(C.TAGS[C.LANG_RU]),
    C.LANG_KZ: _system_kz(C.TAGS[C.LANG_KZ]),
}

# Блок 3/4: один короткий пример на (предмет, язык): [(user, assistant)].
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
    for u, a in FEWSHOT.get((subject, lang), []):
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user_message(task, student_answer, subject, lang, card)})
    return msgs
