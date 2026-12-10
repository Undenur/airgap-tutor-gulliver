# airgap-tutor-gulliver

ИИ-репетитор, который **не говорит ответ**. На вход — условие задачи, ответ ученика, верный ответ,
предмет (математика / физика / химия / информатика) и язык (русский / казахский). На выход — строгий JSON:

```json
{"diagnosis": "…", "steps": ["…", "…", "…"], "question": "…?"}
```

Модель: Qwen3.5-0.8B (GGUF, только текстовая часть) на llama.cpp. Только CPU (4 ядра, 8 ГБ), без сети.

## Архитектура «воздушный зазор»

Верный ответ **никогда** не попадает в промпт модели. Его видят только два детерминированных модуля.

```
             ┌──────── верный ответ ────────┐
             │                              │
 запись ─► normalize ─► forensics ──карточка (без эталона)──┐   │
             │                                              ▼   ▼
             └────► prompt (задача + ответ ученика + карточка) ─► generate (llama-server, GBNF)
                                                                   │
                                   parse (Д/Ш/В → поля) ◄──────────┘
                                          │
                                   firewall (ищет эталон и его формы) ─► json.dumps(ensure_ascii=False)
```

| модуль | что делает |
|---|---|
| `src/config.py` | **единственное место**, где живут имена колонок, значения языков/предметов, ключи выхода, тип поля шагов, параметры модели/сервера/генерации |
| `src/normalize.py` | разбор ответа: число + единицы (с приведением к СИ), дробь, выражение, химформула, вариант A–E (в т.ч. кириллица А/Б/В/Г), да/нет, текст, пусто |
| `src/forensics.py` | «Криминалист»: сверяет ответ ученика с эталоном → карточка: тип ошибки, доказательство **без значения эталона**, уверенность (установлено / вероятно / не установлено), флаг «ученик ответил верно». Блок 1: детекторы «совпадение» и «пустой ответ»; остальные дописываются в список `DETECTORS` |
| `src/prompt.py` | статичная инструкция на языке записи (строго в начале — ради кэша префикса) → (позже) пример по предмету/языку → задача + ответ ученика + карточка. Если ученик ответил верно, его ответ в промпт **не кладётся**. Здесь же GBNF-грамматика формата |
| `src/generate.py` | клиент к llama-server (один процесс, модель грузится один раз), `enable_thinking: false`, низкая температура, `max_tokens≈200`, стоп-последовательности, GBNF; управление процессом сервера |
| `src/parse.py` | размеченный формат `Д: / Ш: / В:` (в казахском `Д: / Қ: / С:`) → поля; 2–4 шага; чистка эха шаблона, нумерации, markdown, `<think>`; обрыв и мусор → запасной текст на нужном языке |
| `src/firewall.py` | «Файрвол»: эталон и его числовые формы (точка/запятая, округления, разделители тысяч) во всех полях → вырезаем предложение/шаг → при поломке запасной текст → повторная проверка. Расширяемый список `DETECTORS` (Блок 2: эквиваленты, sympy, числа словами, варианты, да/нет, казахская морфология) |
| `src/pipeline.py` | сквозной путь одной записи, `predict_one(record)`; ошибка на записи → запасной ответ, прогон не падает |
| `predict.py` | точка входа для организаторов |

## Быстрый старт

### Docker (сдача)

```bash
bash scripts/download_model.sh                    # → models/Qwen3.5-0.8B-Q8_0.gguf (812 МБ)
docker build -f docker/Dockerfile -t airgap-tutor .
docker run --rm --cpus=4 -m 8g --network none -v "$PWD/data:/data" airgap-tutor \
    --input /data/sample_check.csv --output /data/predictions.csv
```

llama.cpp собирается переносимо: `GGML_NATIVE=OFF`, явно AVX2/FMA/F16C (не `-march=native` → нет
`Illegal instruction` на чужом железе). Модель копируется в образ, поэтому всё работает с `--network none`.
Другой квант: `docker build --build-arg MODEL_FILE=Qwen3.5-0.8B-Q4_K_M.gguf …` (и поправить `.dockerignore`).

Eval внутри контейнера:

```bash
docker run --rm --cpus=4 -m 8g --network none -v "$PWD/eval/runs:/app/eval/runs" \
    --entrypoint python airgap-tutor eval/run_eval.py
```

### WSL2 без Docker

Клонируйте репозиторий **внутрь WSL** (`~/…`, не `/mnt/c/…` — там чтение модели в разы медленнее).

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake git curl python3 python3-venv
git clone https://github.com/Undenur/airgap-tutor-gulliver.git ~/airgap-tutor-gulliver && cd ~/airgap-tutor-gulliver
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
bash scripts/build_llama.sh                        # → vendor/llama.cpp/build/bin/llama-server, llama-bench
bash scripts/download_model.sh all                 # Q8_0 + Q5_K_M + Q4_K_M
export LLAMA_SERVER=$PWD/vendor/llama.cpp/build/bin/llama-server
export LLAMA_BENCH=$PWD/vendor/llama.cpp/build/bin/llama-bench
python -m pytest -q
python predict.py --input data/sample_check.csv --output out/predictions.csv
python eval/run_eval.py                            # отчёт → eval/runs/<время>/report.md
bash scripts/bench.sh                              # Q8_0 / Q5_K_M / Q4_K_M → eval/runs/bench-<время>/summary.md
```

Чтобы смоделировать ограничение «4 CPU» в WSL: `taskset -c 0-3 python eval/run_eval.py`.

### Windows без WSL (для разработки)

Официальная сборка llama.cpp `llama-b13132-bin-win-cpu-x64.zip` из релизов
[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/releases), распаковать в `vendor/llama-win/` —
`predict.py` найдёт `vendor/llama-win/llama-server.exe` сам (или `LLAMA_SERVER=…`).

## predict.py

```bash
python predict.py --input data/check.csv --output predictions.csv          # CSV: id, output (строка JSON)
python predict.py --input data/check.csv --output predictions.jsonl        # JSONL: {"id":…, "diagnosis":…, …}
```

- сам поднимает `llama-server`, если на порту его нет (`--threads 4 --ctx-size 2048 --parallel 1` —
  всё в `config.py` / переменных `TUTOR_*`), ждёт health-check, в конце гасит; уже запущенный снаружи
  сервер использует и не трогает;
- формат вывода — `OUTPUT_FORMAT` в `config.py` (или по расширению файла, или `--format`);
- `from src.pipeline import predict_one` — одна запись (dict с колонками из конфига) → dict ответа.

## Когда придут официальные данные

Правим **только** `src/config.py` (и кладём CSV в `data/`):

- `COL_*` — имена входных колонок; `LANG_ALIASES`, `SUBJECT_ALIASES` — значения языков/предметов;
- `OUT_KEYS` / `OUT_DIAGNOSIS` / `OUT_STEPS` / `OUT_QUESTION` — ключи JSON, `STEPS_AS_LIST` — шаги списком или строкой;
- `OUTPUT_FORMAT`, `OUT_COL_ID`, `OUT_COL_JSON` — формат файла ответа.

## Данные

`data/sample_check.csv` — 20 синтетических записей (`scripts/make_sample.py`): 4 предмета × 2 языка; в каждом
языке есть «ученик ответил верно», «пустой ответ», «эталон — маленькое целое (1 или 2)», «вариант ответа A–D»,
«число с единицами, ошибка ×1000». Колонка `case` — описание кейса (пайплайн её игнорирует).

> ⚠️ **Казахские примеры синтетические и требуют вычитки носителем языка.** То же относится к казахским
> инструкциям в `src/prompt.py` и запасным текстам в `src/fallbacks.py`.

## Проверка

```bash
python -m pytest -q                 # без модели: parse, firewall, forensics, config, сквозной путь с моком
python eval/run_eval.py --mock      # обвязка eval без модели
python eval/run_eval.py             # с моделью
```

Метрики eval и шаблон таблицы бенчмарка — в [eval/README.md](eval/README.md).

## Модель

`unsloth/Qwen3.5-0.8B-GGUF` (проверено 10.12.2026: есть Q8_0 812 МБ, Q5_K_M 590 МБ, Q4_K_M 533 МБ; mmproj не
качаем). Запасные репозитории — в комментарии в `config.py`. Веса в git не коммитятся (`models/` в `.gitignore`).
llama.cpp закреплён на `b13132` (`LLAMA_CPP_TAG`).
