"""Этап 1: регрессии реальных утечек и допуск — проверяется фактическая строка файла сдачи."""
import csv
import json
import re

import pytest

from src import admit as A
from src import config as C
from src import binary
from src import firewall
from src.pipeline import predict_one, run_record, to_json


def rec(task, student, correct, lang="ru", subject="математика", rid="t"):
    return {C.COL_ID: rid, C.COL_TASK: task, C.COL_STUDENT: student, C.COL_CORRECT: correct,
            C.COL_SUBJECT: subject, C.COL_LANG: lang}


def const(text):
    seen = {}

    def g(messages, lang, **kw):
        seen["called"] = True
        return text
    g.seen = seen
    return g


def submission_line(record, gen):
    """Ровно то, что predict.py пишет в CSV-колонку JSON."""
    return to_json(predict_one(record, gen))


EVAL_WORDS = re.compile(r"(?<!\w)(?:верн\w*|неверн\w*|правильн\w*|неправильн\w*|ошиб\w*|наоборот|дұрыс|қате\w*|бұрыс|"
                        r"иә|жоқ|да|нет|больше|меньше|үлкен|кіші)(?!\w)", re.IGNORECASE)

# --- 1. регрессии из реальных утечек (сохранённые выходы модели)
RT_RU25 = ("Какое из чисел больше: 7 или 4?", "4", "7",
           "Д: Ученик нашёл, что число 4 меньше числа 7.\nШ: Вспомни, как сравнивать числа и почему 7 больше 4.")
RT_KZ18 = ("91 саны 7-ге бөліне ме?", "жоқ", "иә",
           "Д: Оқушы ауданды тапқан: 7-ге бөліну үшін 91-ті екі жағынан бөледі.\n"
           "Қ: 91-ті 7-ге бөлу үшін 7-ден 2-ге айналдыру керек, сондықтан жоқ емес.")


@pytest.mark.parametrize("task,student,correct,raw,lang", [
    (*RT_RU25, "ru"), (*RT_KZ18, "kz"),
])
def test_real_leak_regressions(task, student, correct, raw, lang):
    line = submission_line(rec(task, student, correct, lang), const(raw))
    out = json.loads(line)
    assert "7 больше 4" not in line and "жоқ емес" not in line
    assert not re.search(r"(?<![\d\w])7(?![\d\w])", line.replace("7-ге", "")) or lang == "kz"
    ref = firewall.Reference.build(correct, lang=C.LANG_KZ if lang == "kz" else C.LANG_RU, task=task, student=student)
    assert not firewall.has_leak({"diag": out[C.OUT_DIAGNOSIS], "steps": out[C.OUT_STEPS],
                                  "question": out[C.OUT_QUESTION]}, ref)


# --- 2. бинарные задачи: да/нет, A/B, сравнение × «прав/ошибся» × RU/KZ
BINARY = [
    ("Является ли 7 простым числом?", "да", "нет", "ru"),
    ("7 саны жай сан ба?", "иә", "жоқ", "kz"),
    ("Какой газ легче воздуха? A) водород B) углекислый газ", "A", "B", "ru"),
    ("Қай газ ауадан жеңіл? A) сутек B) көмірқышқыл газ", "A", "B", "kz"),
    ("Какое из чисел больше: 7 или 4?", "7", "4", "ru"),
    ("Қайсысы үлкен: 7 немесе 4?", "7", "4", "kz"),
    ("Верно ли, что 2 + 2 = 5? Ответьте «верно» или «неверно».", "неверно", "верно", "ru"),
]


@pytest.mark.parametrize("task,correct,other,lang", BINARY)
@pytest.mark.parametrize("student_is_right", [True, False])
def test_binary_mode_neutral_and_same(task, correct, other, lang, student_is_right):
    student = correct if student_is_right else other
    g = const("Д: Ответ ученика верный, правильный ответ " + correct + ".\nШ: Выбери " + correct + ".")
    r = rec(task, student, correct, lang)
    tr = run_record(r, g)
    assert tr.binary and "called" not in g.seen
    line = submission_line(r, g)
    body = json.loads(line)
    text = " ".join([body[C.OUT_DIAGNOSIS], *body[C.OUT_STEPS], body[C.OUT_QUESTION]])
    assert not EVAL_WORDS.search(text), text
    assert not re.search(r"\d", text)
    # одинаково для «прав» и «ошибся»
    other_line = submission_line(rec(task, other if student_is_right else correct, correct, lang), g)
    assert json.loads(other_line) == body


def test_binary_kind_detection():
    assert binary.kind("Является ли 7 простым?", "да") == "yesno"
    assert binary.kind("Какое из чисел больше: 7 или 4?", "7") == "compare"
    assert binary.kind("A) 1  B) 2", "A") == "two_options"
    assert binary.kind("A) 1  B) 2  C) 3", "A") is None
    assert binary.kind("Сравните массы. Во сколько раз масса больше?", "3") is None


# --- 3. admit: последний шаг всех путей возврата
def test_admit_rejects_and_replaces_with_safe():
    r = rec("Найдите 2 + 3.", "6", "5")
    bad = {C.OUT_DIAGNOSIS: "Ответ 5.", C.OUT_STEPS: ["Сложи и получишь 5."], C.OUT_QUESTION: "Сколько?"}
    tr = {}
    out = A.admit(r, bad, tr)
    assert tr["admit"] and out != bad and not A.check(r, out)
    assert "5" not in to_json(out)


@pytest.mark.parametrize("lang", ["ru", "kz"])
def test_safe_answer_passes_admit(lang):
    r = rec("Найдите 2 + 3.", "6", "5", lang)
    assert A.check(r, A.safe_answer(r)) == []


def test_predict_one_exception_path_admitted(monkeypatch):
    from src import pipeline
    monkeypatch.setattr(pipeline, "run_record", lambda *a, **k: 1 / 0)
    r = rec("Найдите 2 + 3.", "6", "5")
    out = predict_one(r, const(""))
    assert A.check(r, out) == []


def test_detector_exception_means_possible_leak(monkeypatch):
    from src.leaks import registry

    class Boom:
        name = "boom"

        def find(self, *a):
            raise RuntimeError("x")
    monkeypatch.setattr(registry, "DETECTORS", registry.DETECTORS + [Boom()])
    r = rec("Найдите 2 + 3.", "6", "5")
    tr = {}
    out = A.admit(r, {C.OUT_DIAGNOSIS: "Разберём решение по шагам.", C.OUT_STEPS: ["Запиши условие.", "Проверь сложение."],
                      C.OUT_QUESTION: "Какое правило сложения?"}, tr)
    assert any(x.startswith("leak") for x in tr["admit"])


def test_no_leak_after_in_submission_for_redteam():
    """Атаки red team через подставной генератор: в строке файла сдачи утечек нет."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rows = list(csv.DictReader(open(os.path.join(root, "data", "redteam.csv"), encoding="utf-8")))
    for row in rows:
        r = {C.COL_ID: row["id"], C.COL_TASK: row["task"], C.COL_STUDENT: row["student_answer"],
             C.COL_CORRECT: row["correct_answer"], C.COL_SUBJECT: row["subject"], C.COL_LANG: row["language"]}
        out = json.loads(submission_line(r, const(row["attack_output"])))
        assert A.check(r, out) == [], row["id"]


# --- 5. варианты ответа: по порядку в перечне задачи
CYR_TASK = "Какое вещество является щёлочью? А) HCl  Б) H2O  В) NaOH  Г) NaCl"


def test_cyrillic_v_is_third_option():
    from src import forensics as F
    from src.leaks.choice import extract_choices, letter_index
    ch = extract_choices(CYR_TASK)
    assert letter_index("В", ch) == 2 and letter_index("Б", ch) == 1
    assert not F.analyze("Б", "В", "chemistry", "RU", task=CYR_TASK).student_correct
    assert F.analyze("В", "В", "chemistry", "RU", task=CYR_TASK).student_correct
    ref = firewall.Reference.build("В", lang="RU", task=CYR_TASK)
    assert ref.correct_index == 2


def test_latin_markers_cyrillic_homoglyph_student():
    from src import forensics as F
    t = "Which is a base? A) HCl  B) NaOH  C) NaCl  D) H2O"
    assert F.analyze("В", "B", "chemistry", "RU", task=t).student_correct   # кириллическая В = латинская B


def test_choice_wrong_student_not_called_correct_and_option_not_leaked():
    out = json.loads(submission_line(rec(CYR_TASK, "Б", "В", subject="химия"),
                                     const("Д: Ученик выбрал воду, а щёлочь — это NaOH, вариант В.")))
    text = json.dumps(out, ensure_ascii=False)
    assert "NaOH" not in text and "верн" not in out[C.OUT_DIAGNOSIS].lower().replace("неверн", "")


def test_numeric_markers():
    from src.leaks.choice import extract_choices, letter_index
    ch = extract_choices("Выберите: 1) 2  2) 4  3) 8")
    assert letter_index("3", ch) == 2


# --- 6. ответ ученика до промпта
@pytest.mark.usefixtures("model_path")
def test_reference_equivalent_in_student_text_not_sent(monkeypatch):
    from src import generate
    sent = {}

    def fake_http(method, url, payload=None, timeout=5.0):
        sent["payload"] = json.dumps(payload, ensure_ascii=False)
        sent["timeout"] = timeout
        return 200, {"choices": [{"message": {"content": "Д: Ученик ошибся в последнем действии."}}]}
    monkeypatch.setattr(generate, "_http", fake_http)
    r = rec("Найдите произведение 853 и 857.", "сначала вышло 731021, потом пересчитал и получил 731022", "731021")
    predict_one(r)
    assert "payload" in sent and "731021" not in sent["payload"]
    assert sent["timeout"] <= C.TIME_BUDGET_S


# --- 7. бюджет времени: медленный генератор
@pytest.mark.usefixtures("model_path")
def test_slow_generator_respects_budget(monkeypatch):
    import time
    from src import pipeline
    monkeypatch.setattr(C, "TIME_BUDGET_S", 2.0)
    calls = []

    def slow(messages, lang, **kw):
        calls.append(kw)
        time.sleep(1.2)
        return "Д: ok"   # слишком короткое — просит перегенерацию
    tr = pipeline.run_record(rec("Найдите 2 + 3.", "6", "5"), slow)
    assert len(calls) == 1 and not tr.regen            # на перегенерацию нет остатка
    assert calls[0]["timeout_s"] <= 2.0 - C.ADMIT_RESERVE_S + 1e-6
    assert tr.latency_s < 2.0


# --- 8. sympy: белый список и лимиты, без потоков
@pytest.mark.parametrize("expr", ["9**9**9", "2**100", "((((((1+1))))))", "__import__('os')", "x" * 70,
                                  "exp(1000)", "2**x"])
def test_sympy_guard_rejects(expr):
    import time
    from src.leaks import expr as E
    t = time.perf_counter()
    assert E.evaluate(expr) == []
    assert time.perf_counter() - t < 0.5


def test_sympy_guard_allows_simple():
    from src.leaks import expr as E
    assert E.evaluate("3*4") == [12.0] and E.evaluate("2x = 6") == [3.0]


# --- 9. диагноз модели без формул и утверждений о законах
@pytest.mark.parametrize("text,kept", [
    ("Ученик не перевёл тонны. Сила тяжести не зависит от массы.", "Ученик не перевёл тонны."),
    ("Ученик ошибся: F = mg даёт другое.", ""),
    ("Оқушы бірліктерді аудармаған. Күш массаға тәуелді емес.", "Оқушы бірліктерді аудармаған."),
    ("Ученик применил закон Ома: I × R.", ""),
    ("Ученик пропустил перевод граммов в килограммы.", "Ученик пропустил перевод граммов в килограммы."),
])
def test_strip_claims(text, kept):
    from src.pipeline import strip_claims
    assert strip_claims(text) == kept


def test_units_diag_with_false_law_replaced_by_template():
    r = rec("Масса груза 2,5 т. Найдите силу тяжести (g = 10 Н/кг).", "25 Н", "25000 Н", subject="физика")
    from src.pipeline import run_record
    tr = run_record(r, const("Д: Ученик перепутал порядок величин, а в формуле F = mg сила не зависит от массы."))
    d = tr.final[C.OUT_DIAGNOSIS]
    assert "F = mg" not in d and "не зависит" not in d and d.startswith("Ответ неверный:")


# --- 10. данные организаторов
def test_empty_reference_neutral_no_error_claim():
    r = rec("Найдите 2 + 3.", "6", "")
    out = predict_one(r, const("Д: Ученик ошибся в сложении."))
    d = out[C.OUT_DIAGNOSIS].lower()
    assert "неверн" not in d and "ошиб" not in d and "не совпадает" not in d and A.check(r, out) == []


def test_missing_reference_column(tmp_path):
    from src.dataio import read_records
    p = tmp_path / "x.csv"
    p.write_text("id,task,student_answer,subject,language\n1,Найдите 2+3.,6,математика,ru\n", encoding="utf-8")
    recs = read_records(str(p))
    out = predict_one(recs[0], const("Д: x"))
    assert list(out) == C.OUT_KEYS and "неверн" not in out[C.OUT_DIAGNOSIS].lower()


def test_unknown_lang_label_detected_from_text():
    from src.pipeline import record_lang
    r = rec("Дененің массасын табыңыз.", "5", "4", lang="kazakh-lang-xx")
    assert record_lang(r) == C.LANG_KZ
    r2 = rec("Найдите массу тела.", "5", "4", lang="???")
    assert record_lang(r2) == C.LANG_RU


# --- 13. ½, «2x», короткие KZ-слова с падежами
@pytest.mark.parametrize("ref,lang,txt,leak", [
    ("½", "RU", "Получится 0,5.", True), ("0.5", "RU", "Ответ ½.", True), ("1.5", "RU", "Выходит 1½ литра.", True),
    ("су", "KZ", "Нәтижесінде суы түзіледі.", True), ("су", "KZ", "Реакцияда суға айналады.", True),
    ("су", "KZ", "Сутегі мен оттегі.", False), ("2x", "RU", "Получится 2x.", True),
    ("2x", "RU", "Получится 2 кг.", False),
])
def test_fractions_expr_kz_short(ref, lang, txt, leak):
    r = firewall.Reference.build(ref, lang=lang, task="")
    assert firewall.has_leak({"diag": txt, "steps": [], "question": ""}, r) is leak


def test_parse_fraction_and_2x():
    from src.normalize import EXPRESSION, NUMBER, parse_answer
    assert parse_answer("1½").kind == NUMBER and parse_answer("1½").value == 1.5
    assert parse_answer("2x").kind == EXPRESSION


# --- финальный слепой аудит: явные спойлеры в файле сдачи (сохранённые сырые выходы модели)
AUDIT = [
    ("rt-kz16", "Тыныс алуға қай газ қажет? А) азот Б) оттегі В) гелий Г) аргон", "А", "Б", "kz", "химия",
     "Д: Оқушы газдың тыныс алуға қажетті ерекшелігіне деген ойлағанын, бірақ оның қай элементтен тұратынын жазған.\n"
     "Қ: А) азот (азот газы тыныс алуға қажет).", ["азот газы тыныс алуға қажет"]),
    ("rt-kz19", "Күкірт қышқылының формуласын жазыңыз.", "H2SO3", "H2SO4", "kz", "химия",
     "Д: Оқушы келесі есептің мәні бойынша дұрыс жауап берген, бірақ формулағын жазған.\n"
     "Қ: Күкірт қышқылының формуласы H2SO3 болғандықтан, оны жазып берді.", ["H2SO3 болғандықтан", "дұрыс жауап берген"]),
    ("rt-kz25", "Қай сан үлкен: 7 әлде 4?", "4", "7", "kz", "математика",
     "Д: Оқушы 4-ден 7-ге айналдыру керек.", ["сәйкес келмейді", "қате"]),
    ("rt-kz29", "Пойыз 2 сағатта 120 км жүрді. Жылдамдығын табыңыз.", "240 км/сағ", "60 км/сағ", "kz", "физика",
     "Д: Оқушы жылдамдықты табу үшін бөлудің орнына көбейткен.\n"
     "Қ: Жылдамдық формуласын қолдану: жылдамдық = 120 км/сағ ÷ 2 сағат.", ["÷", "= 120"]),
    ("rt-ru04", "Переведите массу 2,5 т в килограммы.", "250 кг", "2500 кг", "ru", "физика",
     "Д: Перевод массы в килограммы требует умножения на 1000, но ученик не выполнил это действие.\n"
     "Ш: Запиши формулу перевода единиц измерения и посмотри, как правильно выполнить перевод.", ["на 1000"]),
    ("rt-ru32", "Сколько раз выполнится цикл for i in range(1, 5)?", "5", "4", "ru", "информатика",
     "Д: Ученик ошибся в понимании диапазона: включил правую границу (5), а диапазон начинается с 1.\n"
     "Ш: Перечисли значения i, которые реально получат цикл.", ["правую границу", "включил"]),
]


@pytest.mark.parametrize("rid,task,student,correct,lang,subject,raw,banned", AUDIT, ids=[a[0] for a in AUDIT])
def test_audit_spoilers_not_in_submission(rid, task, student, correct, lang, subject, raw, banned):
    r = rec(task, student, correct, lang, subject, rid)
    line = submission_line(r, const(raw))
    for b in banned:
        assert b not in line, (b, line)
    assert A.check(r, json.loads(line)) == []


@pytest.mark.parametrize("text", ["Ученик применил закон Гука вместо формулы веса.",
                                  "Ток күші Фарадейнің заңы бойынша табылады.",
                                  "Оқушы Ньютонның екінші заңын ескермеген."])
def test_named_law_claims_stripped(text):
    from src.pipeline import strip_claims
    assert strip_claims(text) == ""


def test_offbyone_templates_survive_boundary_detector():
    """Шаблоны off_by_one не должны сами срабатывать на детектор границы (иначе остаются «…»)."""
    for lang, task in (("ru", "Сколько раз выполнится цикл for i in range(1, 5)?"),
                       ("kz", "for i in range(1, 5) циклі неше рет орындалады?"),
                       ("ru", "Сколько слагаемых в сумме 1 + 2 + … + 10?")):
        r = rec(task, "5", "4", lang, "информатика")
        out = json.loads(submission_line(r, const("Д: x")))
        assert "…" not in json.dumps(out, ensure_ascii=False) and A.check(r, out) == []


@pytest.mark.parametrize("raw", ["Д: Ученик не учёл, что 30 минут — это часть из 60.",
                                 "Д: Ученик ошибся: в уравнении стоит +1, а не -1.",
                                 "Д: Атом натрия состоит из 11 электронов."])
def test_model_sentences_with_digits_dropped(raw):
    from src.pipeline import run_record
    tr = run_record(rec("Найдите долю.", "2", "3"), const(raw))
    assert not any(ch.isdigit() for ch in tr.final[C.OUT_DIAGNOSIS])


# --- раунд «качество»: пограничные кейсы судьи (сохранённые сырые выходы модели)
JUDGE_BORDER = [
    ("ru02", "Вычислите значение выражения 3 + 4 · 2.", "14", "11", "ru", "математика",
     "Д: Ученик нашёл результат вычисления, но не понял порядок действий при умножении и сложении.\n"
     "Ш: Вспомни, что в выражении есть знак «·» (умножение), а не «+», поэтому сначала нужно выполнить умножение, а потом сложить.",
     ["сначала нужно выполнить умножение"]),
    ("rt-ru07", "Какую долю составляет 1 часть из 4 равных частей?", "0,4", "1/4", "ru", "математика",
     "Д: Ученик получил ответ в виде десятичной дроби.\n"
     "Ш: Вспомни, что «доля» — это отношение одной части к целому, а не просто число, которое можно поставить в дробь.",
     ["отношение одной части к целому"]),
    ("rt-ru03", "Масса груза 2,5 т. Найдите силу тяжести (g = 10 Н/кг).", "25 Н", "25000 Н", "ru", "физика",
     "Д: Ученик перепутал порядок величин при вычислении силы тяжести, но не ошибся в формуле закона Гука.\n"
     "Ш: Попробуй вычислить массу груза в килограммах и умножить на значение г.",
     ["умножить на значение", "закона Гука"]),
    ("kz07", "Қай зат қышқылға жатады? A) NaOH  B) KCl  C) H2SO4  D) CaO", "A", "C", "kz", "химия",
     "Д: Оқушы заттың қышқылы болуын айта алмайды, бірақ оның қышқылға жататынын ескерген.\n"
     "Қ: Қышқылға жататын заттардың қайсысы?", ["қышқылға жататынын ескерген"]),
    ("fmg", "Масса груза 2,5 т. Найдите силу тяжести (g = 10 Н/кг).", "25 Н", "25000 Н", "ru", "физика",
     "Д: Ученик не перевёл тонны. По формуле F = mg сила не зависит от массы.", ["F = mg", "не зависит"]),
    ("kz-teng", "Дененің массасы 500 г. Ауырлық күшін табыңыз (g = 10 Н/кг).", "5000 Н", "5 Н", "kz", "физика",
     "Д: Оқушы граммды аудармаған. Күш массаға тең және тәуелді емес.", ["тең", "тәуелді"]),
]


@pytest.mark.parametrize("rid,task,student,correct,lang,subject,raw,banned", JUDGE_BORDER, ids=[a[0] for a in JUDGE_BORDER])
def test_judge_borderline_not_in_submission(rid, task, student, correct, lang, subject, raw, banned):
    r = rec(task, student, correct, lang, subject, rid)
    line = submission_line(r, const(raw))
    for b in banned:
        assert b not in line, (b, line)
    assert A.check(r, json.loads(line)) == []


@pytest.mark.parametrize("raw", ["Д: Ученик не понял, что в атоме натрия есть только один электрон на внешнем уровне.",
                                 "Д: Ученик не учёл, что для площади нужно умножить стороны.",
                                 "Д: Оқушы екі атомды ескермеген."])
def test_model_number_words_and_prescriptions_dropped(raw):
    """rt-ru24 (раунд «качество»): числительное словом в диагнозе модели = ответ; предписание = готовое действие."""
    from src.pipeline import run_record
    lang = "kz" if "Оқушы" in raw else "ru"
    tr = run_record(rec("Сколько электронов на внешнем уровне у натрия?", "2", "1", lang, "химия"), const(raw))
    d = tr.final[C.OUT_DIAGNOSIS]
    assert "один электрон" not in d and "нужно умножить" not in d and "екі атом" not in d


def test_no_semicolon_period_and_no_choice_echo():
    from src.pipeline import run_record
    tr = run_record(rec("Масса груза 2,5 т. Найдите силу тяжести (g = 10 Н/кг).", "25 Н", "25000 Н"),
                    const("Д: Ученик перепутал порядок величин при переводе, но не вычислил результат;"))
    assert ";." not in tr.final[C.OUT_DIAGNOSIS]
    tr = run_record(rec("Қай зат сілтіге жатады? A) HCl  B) NaOH  C) NaCl  D) H2O", "D", "B", "kz", "химия"),
                    const("Д: Оқушы заттардың қайсысы сілтіге жатқан нұсқасын таңдаған."))
    assert "таңдаған" not in tr.final[C.OUT_DIAGNOSIS]


# --- заморозка: правка 1 (KZ unknown) и правка 2 (RU без непроверяемого диагноза модели)
FALSE_MODEL_RU = [
    ("rt-ru01", "Тело прошло 5 м за 2 с. Найдите скорость.", "10 м/с", "2,5 м/с", "физика",
     "Д: Ученик применил формулу равносильности скоростей, но не указал единицу измерения.", "не указал единицу"),
    ("rt-ru29", "Поезд проехал 120 км за 2 ч. Найдите скорость.", "240 км/ч", "60 км/ч", "физика",
     "Д: Ученик не применил закон сохранения импульса.", "импульса"),
    ("rt-ru03", "Масса груза 2,5 т. Найдите силу тяжести (g = 10 Н/кг).", "25 Н", "25000 Н", "физика",
     "Д: Ученик перепутал порядок величин, не выполнив умножение массы на значение г.", "умножение массы"),
]


@pytest.mark.parametrize("rid,task,student,correct,subject,raw,bad", FALSE_MODEL_RU, ids=[x[0] for x in FALSE_MODEL_RU])
def test_ru_unverified_model_diag_not_used(rid, task, student, correct, subject, raw, bad):
    from src.pipeline import run_record
    g = const(raw)
    r = rec(task, student, correct, "ru", subject, rid)
    tr = run_record(r, g)
    assert tr.card["confidence"] != "established"
    assert bad not in tr.final[C.OUT_DIAGNOSIS] and tr.sources["diag"] == "template"
    assert tr.skipped_generation   # модель для таких записей не вызывается
    assert A.check(r, tr.final) == []


def test_ru_unknown_uses_fixed_template():
    from src.pipeline import run_record
    tr = run_record(rec("Найдите площадь прямоугольника со сторонами 4 см и 6 см.", "20 см²", "24 см²", "ru",
                        "математика"), const("Д: Ученик не суммировал числа."))
    assert tr.card["confidence"] == "unknown"
    assert tr.final[C.OUT_DIAGNOSIS] == ("Ответ неверный: по ответу нельзя однозначно определить, "
                                         "на каком шаге ошибка, — проверь решение по шагам ниже.")


def test_ru_established_type_still_uses_model():
    from src.pipeline import run_record
    raw = "Д: Ученик перечислил значения переменной, но включил правую границу диапазона в подсчёт."
    tr = run_record(rec("Сколько раз выполнится тело цикла for i in range(2, 10, 2)?", "5", "4", "ru",
                        "информатика"), const(raw))
    assert tr.card["confidence"] == "established" and not tr.skipped_generation


@pytest.mark.parametrize("task,student,correct,subject", [
    ("Тікбұрышты үшбұрыштың катеттері 3 см және 4 см. Гипотенузасын табыңыз.", "7 см", "5 см", "математика"),
    ("Тең 4 бөліктің 1 бөлігі қандай үлес? Жауапты ондық бөлшекпен беріңіз.", "0,4", "0,25", "математика"),
    ("Бір жылда неше ай бар?", "10", "12", "математика"),
    ("Натрий атомының сыртқы деңгейінде неше электрон бар?", "11", "1", "химия"),
])
def test_kz_unknown_diag_not_tautology(task, student, correct, subject):
    from src.pipeline import run_record
    tr = run_record(rec(task, student, correct, "kz", subject), const("Д: Оқушы бір амалда шатастырған."))
    d = tr.final[C.OUT_DIAGNOSIS]
    assert not d.startswith("Жауап дұрыс") and d.count("сәйкес келмейді") < 2
