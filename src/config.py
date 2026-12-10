"""Единый конфиг. Когда придут официальные CSV — меняем только этот файл.

Все имена колонок, значения языков/предметов, выходные ключи и параметры
инференса живут здесь. Остальной код импортирует их отсюда.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------
# Входной CSV
# --------------------------------------------------------------------------
COL_ID = "id"
COL_TASK = "task"              # условие задачи
COL_STUDENT = "student_answer"  # ответ ученика
COL_CORRECT = "correct_answer"  # верный ответ (видят ТОЛЬКО forensics и firewall)
COL_SUBJECT = "subject"
COL_LANG = "language"

INPUT_COLUMNS = [COL_ID, COL_TASK, COL_STUDENT, COL_CORRECT, COL_SUBJECT, COL_LANG]
REQUIRED_COLUMNS = [COL_TASK, COL_STUDENT]   # нет колонки эталона → режим «без эталона» (нейтральные подсказки)
# Синонимы заголовков входного файла (сравнение без регистра, «_»/«-»/«.» = пробел).
# Порядок важен: сначала ищется точное совпадение по всем колонкам, потом вхождение.
COLUMN_SYNONYMS = {
    COL_ID: ["id", "№", "номер", "nomer", "record id", "item id", "row id", "идентификатор", "нөмір", "uid", "qid"],
    COL_STUDENT: ["student answer", "student_answer", "student response", "pupil answer", "user answer",
                  "ответ ученика", "ответ студента", "ответ учащегося", "оқушы жауабы", "оқушының жауабы",
                  "student", "ученик", "оқушы"],
    COL_CORRECT: ["correct answer", "correct_answer", "right answer", "reference answer", "reference", "gold",
                  "expected answer", "true answer", "answer", "верный ответ", "правильный ответ", "эталон",
                  "ответ", "дұрыс жауап", "дұрыс жауабы", "жауап"],
    COL_TASK: ["task", "problem", "question", "task text", "problem text", "statement", "prompt", "condition",
               "задача", "условие", "условие задачи", "текст задачи", "вопрос", "задание", "есеп", "есептің шарты",
               "шарты", "тапсырма", "сұрақ"],
    COL_SUBJECT: ["subject", "discipline", "topic", "предмет", "дисциплина", "пән", "сабақ"],
    COL_LANG: ["language", "lang", "locale", "язык", "тіл", "language code"],
}
CSV_ENCODING = "utf-8-sig"  # переварит и BOM, и обычный utf-8
CSV_DELIMITER = ","

# --------------------------------------------------------------------------
# Языки и предметы: сырые значения из CSV -> канонический код
# --------------------------------------------------------------------------
LANG_RU = "RU"
LANG_KZ = "KZ"
LANG_ALIASES = {
    LANG_RU: ["ru", "rus", "рус", "русский", "russian", "рус.", "орыс", "орысша"],
    LANG_KZ: ["kz", "kk", "kaz", "қаз", "каз", "казахский", "қазақ", "қазақша",
              "қазақ тілі", "kazakh", "kz-kz", "kk-kz"],
}
DEFAULT_LANG = LANG_RU

SUBJ_MATH = "math"
SUBJ_PHYS = "physics"
SUBJ_CHEM = "chemistry"
SUBJ_CS = "cs"
SUBJECT_ALIASES = {
    SUBJ_MATH: ["math", "mathematics", "математика", "матем", "алгебра", "геометрия"],
    SUBJ_PHYS: ["physics", "phys", "физика"],
    SUBJ_CHEM: ["chemistry", "chem", "химия"],
    SUBJ_CS: ["cs", "informatics", "computer science", "информатика", "инфо", "programming"],
}
DEFAULT_SUBJECT = SUBJ_MATH

# --------------------------------------------------------------------------
# Выход
# --------------------------------------------------------------------------
OUT_DIAGNOSIS = "diagnosis"
OUT_STEPS = "steps"
OUT_QUESTION = "question"
OUT_KEYS = [OUT_DIAGNOSIS, OUT_STEPS, OUT_QUESTION]
STEPS_AS_LIST = True        # True: list[str]; False: одна строка, шаги через STEPS_JOINER
STEPS_JOINER = "\n"
MIN_STEPS = 2
MAX_STEPS = 4

# Формат файла сдачи (флаг --format или TUTOR_OUTPUT_FORMAT):
#   csv          — id + колонка OUT_COL_JSON со строкой JSON (по умолчанию для .csv)
#   jsonl        — {"id": …, "diagnosis": …, "steps": …, "question": …}
#   jsonl3       — ровно 3 ключа OUT_KEYS в строке, порядок строк = порядок входа
#   jsonl-nested — {"id": …, "output": {3 ключа}}
OUTPUT_FORMATS = ("csv", "jsonl", "jsonl3", "jsonl-nested")
OUTPUT_FORMAT = os.environ.get("TUTOR_OUTPUT_FORMAT", "csv")
CHECKPOINT_EVERY = 20       # predict.py: сброс промежуточных результатов на диск каждые N записей
OUT_COL_ID = COL_ID
OUT_COL_JSON = "output"     # в CSV: колонка со строкой JSON
OUTPUT_ALSO_FLAT_COLUMNS = False  # дублировать поля отдельными колонками в CSV


def _kv(env: str) -> dict:
    """«a=b;c=d» → {a: b, c: d}."""
    out = {}
    for part in os.environ.get(env, "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# Явное соответствие колонок входа (важнее синонимов): TUTOR_COLUMNS="task=Условие;student_answer=Ответ"
# или predict.py --col task=Условие --col student_answer=Ответ
COLUMN_OVERRIDES = _kv("TUTOR_COLUMNS")
# Имена ключей в файле сдачи (внутри пайплайна — всегда OUT_KEYS): TUTOR_OUT_KEYS="diagnosis=diag;steps=hints"
# или predict.py --out-key diagnosis=diag. Имена колонок id/JSON: --out-id, --out-col.
OUT_KEY_NAMES = {k: k for k in OUT_KEYS}
OUT_KEY_NAMES.update({k: v for k, v in _kv("TUTOR_OUT_KEYS").items() if k in OUT_KEY_NAMES})
OUT_COL_ID = os.environ.get("TUTOR_OUT_ID", OUT_COL_ID)
OUT_COL_JSON = os.environ.get("TUTOR_OUT_COL", OUT_COL_JSON)

# --------------------------------------------------------------------------
# Модель
# --------------------------------------------------------------------------
# Проверено 2026-12-10: unsloth/Qwen3.5-0.8B-GGUF содержит все три кванта.
# Запасные: bartowski/Qwen_Qwen3.5-0.8B-GGUF (префикс Qwen_), ggml-org (только Q8_0/Q4_0).
MODEL_REPO = "unsloth/Qwen3.5-0.8B-GGUF"
MODEL_FILES = {
    "Q8_0": "Qwen3.5-0.8B-Q8_0.gguf",      # 811 843 840 байт
    "Q5_K_M": "Qwen3.5-0.8B-Q5_K_M.gguf",  # 590 057 728 байт
    "Q4_K_M": "Qwen3.5-0.8B-Q4_K_M.gguf",  # 532 517 120 байт
}
MODEL_QUANT = os.environ.get("TUTOR_QUANT", "Q5_K_M")  # prefill ~2× быстрее Q8_0 (bench)
MODEL_DIR = os.environ.get("TUTOR_MODEL_DIR", str(ROOT / "models"))


def model_path(quant: str | None = None) -> str:
    override = os.environ.get("TUTOR_MODEL")
    if override and quant is None:  # явный квант (bench) важнее переопределения
        return override
    return str(Path(MODEL_DIR) / MODEL_FILES[quant or MODEL_QUANT])


# --------------------------------------------------------------------------
# llama-server
# --------------------------------------------------------------------------
LLAMA_SERVER_BIN = os.environ.get("LLAMA_SERVER", "llama-server")
SERVER_HOST = os.environ.get("TUTOR_HOST", "127.0.0.1")
SERVER_PORT = int(os.environ.get("TUTOR_PORT", "8080"))
SERVER_THREADS = int(os.environ.get("TUTOR_THREADS", "4"))
SERVER_THREADS_BATCH = int(os.environ.get("TUTOR_THREADS_BATCH", "4"))
SERVER_CTX = int(os.environ.get("TUTOR_CTX", "2048"))
SERVER_PARALLEL = int(os.environ.get("TUTOR_PARALLEL", "1"))
SERVER_BATCH = 512
SERVER_EXTRA_ARGS: list[str] = [
    "--no-webui",
    "--jinja",                # нужен для chat_template_kwargs (enable_thinking)
    # --cache-reuse не ставим: для гибридной модели сервер его отключает. Префикс
    # (system) переиспользуется и без него — через чекпойнты контекста (см. bench).
    "--reasoning", "off",     # подстраховка к chat_template_kwargs enable_thinking=false
]
# Сборка llama.cpp, под которую проверены флаги (docker/Dockerfile, WSL2-инструкции).
LLAMA_CPP_TAG = "b13132"
SERVER_STARTUP_TIMEOUT_S = 180
# Обрабатывать записи, сгруппировав по языку: смена языка = смена system-префикса
# = промах кэша. Порядок строк в выходном файле сохраняется исходный.
GROUP_BY_LANG = True
SERVER_HEALTH_INTERVAL_S = 0.25

# --------------------------------------------------------------------------
# Генерация
# --------------------------------------------------------------------------
GEN_MAX_TOKENS = int(os.environ.get("TUTOR_MAX_TOKENS", "80"))   # Блок 3: модель пишет только диагноз (+1 шаг)
GEN_TEMPERATURE = 0.2
GEN_TOP_P = 0.9
GEN_TOP_K = 20
GEN_REPEAT_PENALTY = 1.05
GEN_SEED = 42
GEN_ENABLE_THINKING = False
REQUEST_TIMEOUT_S = 60
# Бюджет времени на запись: генерация обрывается сервером (t_max_predict_ms) так,
# чтобы уложиться в TIME_BUDGET_S от начала записи; недостающие поля — из шаблонов.
TIME_BUDGET_S = float(os.environ.get("TUTOR_BUDGET", "8.0"))
REGEN_BUDGET_S = 3.0   # перегенерация (Файрвол/качество) — только если прошло меньше
ADMIT_RESERVE_S = 0.7    # резерв бюджета на проверки, admit и сериализацию
REGEN_MARGIN_S = 0.5     # перегенерация — только если остаток ≥ типичная генерация + запас
GEN_PREDICT_CAP_S = 5.0  # потолок фазы генерации первого вызова: остаток бюджета — на разбор промпта на слабом CPU
REGEN_MAX_TOKENS = 70
# Свой шаг модели выключен: судья находил в нём готовый алгоритм («сначала умножь, потом сложи») и
# фактические ошибки. Шаги — только вычитываемые шаблоны со слотами.
MODEL_STEP = os.environ.get("TUTOR_MODEL_STEP", "0") == "1"
# KZ: одно короткое предложение продолжения диагноза (≤ ~25 токенов) или ничего
KZ_MAX_TOKENS = 40
# Языки, где диагноз модели допускается только при установленном типе ошибки (forensics.ESTABLISHED);
# при «вероятно»/«не установлено» модель не вызывается, все поля — шаблоны.
MODEL_DIAG_ESTABLISHED_ONLY = tuple(x for x in os.environ.get("TUTOR_MODEL_DIAG_ESTABLISHED_ONLY", "RU").split(",") if x)
KZ_DIAG_MAX_WORDS = 14
# GBNF-грамматика формата Д/Ш×(2–4)/В: модель физически не может выдать мусор,
# а генерация заканчивается сразу после вопроса (экономия токенов).
GEN_USE_GRAMMAR = os.environ.get("TUTOR_GRAMMAR", "1") == "1"
GRAMMAR_MAX_STEPS = 3          # грамматика разрешает MIN_STEPS..это (≤ MAX_STEPS)
GRAMMAR_DIAG_CHARS = (20, 230)  # длины строк в символах
GRAMMAR_STEP_CHARS = (15, 160)
GRAMMAR_QUESTION_CHARS = (8, 160)
PROMPT_WITH_EXAMPLE = os.environ.get("TUTOR_EXAMPLE", "1") == "1"
# Стоп после блока вопроса: модель обычно начинает новую запись / повтор.
GEN_STOP = ["\n\n\n", "<|im_end|>", "</s>", "\nЗадача:", "\nЕсеп:", "\n###"]

# --------------------------------------------------------------------------
# Метки размеченного формата ответа модели (D/S/Q)
# --------------------------------------------------------------------------
TAGS = {
    LANG_RU: {"diag": "Д", "step": "Ш", "question": "В"},
    LANG_KZ: {"diag": "Д", "step": "Қ", "question": "С"},  # Диагноз / Қадам / Сұрақ
}
