# airgap-tutor-gulliver

[![CI](https://github.com/Undenur/airgap-tutor-gulliver/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Undenur/airgap-tutor-gulliver/actions/workflows/ci.yml)

ИИ-репетитор, который **не говорит ответ** — решение ИИ-хакатона «AI for Education» (шаблон и ТЗ:
[Pavlentiyys/ai-hackathon-example](https://github.com/Pavlentiyys/ai-hackathon-example)). Сервис `POST /tutor`
принимает строку CSV (`id, subject, language, task, correct_answer, student_answer`) и возвращает JSON:

```json
{"diagnosis": "…", "hint_steps": ["…", "…", "…"], "check_question": "…?"}
```

Модель: Qwen3.5-0.8B (GGUF Q5_K_M) на llama.cpp базового образа организаторов. Только CPU, без сети.

## Для жюри: сборка и запуск

Образ строится `FROM ghcr.io/pavlentiyys/ai-hackathon-base:latest` (корневой `Dockerfile`). Модель —
`models/model.gguf` из [релиза `model-q5_k_m`](https://github.com/Undenur/airgap-tutor-gulliver/releases/tag/model-q5_k_m) (тот же файл, что
`Qwen3.5-0.8B-Q5_K_M.gguf` из `unsloth/Qwen3.5-0.8B-GGUF`, SHA-256 `c3ef5827…0581b`; см. `kaggle/`).
Блок ниже — официальный запуск из ТЗ (сеть без интернета, `--read-only`) и бенч организаторов из той же сети;
CI выполняет его **дословно** на свежем clone (job `readme-scenario`).

<!-- organizer-start -->
```bash
mkdir -p models
[ -s models/model.gguf ] || curl -L --fail -o models/model.gguf https://github.com/Undenur/airgap-tutor-gulliver/releases/download/model-q5_k_m/model.gguf
echo "c3ef5827b322c4be08a3a26ce424460d8b37daf593356c2cc1f4e40a7ab0581b  models/model.gguf" | sha256sum -c
docker build -t team-image .
docker network create --internal evalnet
docker run -d --name tutor --network=evalnet --cpuset-cpus=0-3 --cpus=4 --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:size=512m team-image
until docker run --rm --network=evalnet --entrypoint curl team-image -sf http://tutor:8000/health; do sleep 2; done
docker run --rm --network=evalnet -v "$PWD:/w" -w /w --entrypoint python3 team-image -m bench.run_bench --url http://tutor:8000 --csv data/check.csv
```
<!-- organizer-end -->

- **Результат:** `BENCH_REPORT.md` (метрики, SHA-256 модели, ответы на все 100 записей `data/check.csv`).
  Локально без Docker: `make serve` поднимает тот же сервис (нужен `llama-server` в PATH или `LLAMA_SERVER=…`).
- **Время:** модель грузится за ~2 с; ответ — в среднем ~1–3 с, бюджет записи 8 с (лимит ТЗ — 10 с в среднем, 30 с max).
- **Офлайн:** верный ответ в промпт модели не попадает никогда (см. «Архитектура»); в образе только базовая модель.
- Старый CLI (`predict.py`, CSV → CSV, `docker/Dockerfile`) сохранён для пакетной проверки.

## Подход (кратко)

1. **Поиск похожей задачи в `data/train.csv` (RAG, `src/rag.py`).** По условию (TF-IDF по символьным 4-граммам,
   числа заменены на 0) находится ближайшая задача того же языка и предмета → тема. Криминалист (`src/forensics.py`)
   по ответу ученика и эталону решает «верно / неверно»; для неверного берётся тип ошибки темы (если в теме он один
   или явно преобладает). Из эталонов репетитора этой группы (тема × язык × тип ошибки) берутся диагноз, шаги и
   вопрос — **только фразы о методе**: без чисел и формул, либо одинаковые в ≥ 80% задач группы; химические формулы —
   только из нашего условия; тип ошибки в теме — голосованием 5 ближайших задач. Верный ответ в поиск не передаётся; модель здесь не вызывается.
   На check.csv: тема найдена в 100/100; сходство у знакомых тем ≥ 0,73, у «чужих» (тема исключена) ≤ 0,33 →
   порог 0,5. Ниже порога (новые темы закрытого набора) — пайплайн ниже.
2. **Пайплайн «воздушный зазор»** (раздел ниже): Криминалист → карточка ошибки → модель пишет только продолжение
   диагноза → шаблоны шагов и вопроса → Файрвол.
3. **Все поля** (и из RAG, и из модели, и из шаблонов) проходят `firewall.final_pass` и последний шлюз `admit`:
   утечка верного ответа (числа, выражения, дроби, единицы, обратимые подсказки «умножь на 8»), язык записи,
   формат. Не прошло — безопасный ответ без утверждений о решении.

**Данные и модели.** Модель — только Qwen3.5-0.8B (GGUF Q5_K_M от `unsloth/Qwen3.5-0.8B-GGUF`), без дообучения;
Kaggle-ноутбук `kaggle/airgap_tutor_model.ipynb` воспроизводит `model.gguf` по SHA-256 и прогоняет тесты
(ссылка на ноутбук в Kaggle — в форме сдачи). Данные: `data/train.csv` (эталоны для RAG), `data/check.csv`
(проверка), собственные синтетические `data/sample_check.csv` и `data/redteam.csv` (атаки на утечку). Других
моделей и внешних API нет.

**ИИ-инструменты при разработке.** Claude Code (Anthropic) — написание и рефакторинг кода, тесты, ревью,
слепые проверки ответов на спойлеры и качество (как «судья» на выборках). Внутри образа работает только Qwen3.5-0.8B.

**Известные ограничения.**
- Темы закрытого набора, которых нет в train.csv (~20%), идут через шаблоны: диагноз там часто общий
  («нельзя однозначно определить, на каком шаге ошибка»), шаги — по типу ошибки, а не по задаче.
- Если в теме train.csv несколько типов ошибки без явного лидера, диагноз из RAG не берётся (на check.csv — 3 из 71).
- Тип ошибки внутри темы не проверяется пересчётом: берётся тип, типичный для темы.

## Архитектура «воздушный зазор»

Верный ответ **никогда** не попадает в промпт модели. Его видят только два детерминированных модуля.

```
             ┌──────── верный ответ ────────┐
             │                              │
 запись ─► normalize ─► forensics ──карточка (без эталона)──┐   │
   │                                                        ▼   ▼
   ├──► extract (цель, данные с единицами, формулы, код, признак варианта, тема — детерминированно из условия)
   │
   └──► prompt (задача + ответ ученика + карточка + 1 пример предмет×язык) ─► generate (GBNF: «Д: …» [+ «Ш: …»], ≤80 ток.)
                                                                   │
        firewall.cut_pass + quality + сверка с типом ошибки Криминалиста ◄┘   (перегенерация, если прошло < 4 с)
                                          │
   диагноз  = детерминированное начало по карточке («Ответ неверный: …» / «Жауап қате: …»)
              + продолжение модели (или шаблон, если модель отбракована / противоречит карточке)
   шаги     = [свой шаг модели, если прошёл проверки и содержит термин задачи] + шаблон типа ошибки со слотами
   вопрос   = шаблон типа ошибки со слотами из условия
                                          │
                       firewall.final_pass (повторная проверка всех полей) ─► json.dumps(ensure_ascii=False)
```

**Разделение труда (Блок 3).** Модель пишет только то, что шаблоном не сделать: одно-два предложения о том, в чём
именно ошибся ученик, и по желанию один свой шаг. Всё остальное детерминировано: начало диагноза — из карточки
Криминалиста (для бинарных задач нейтральное «Разберём рассуждение: …», чтобы «неверно» не выдавало ответ),
шаги и вопрос — из библиотеки шаблонов с подстановкой слотов `{goal}`, `{d1}`, `{d2}`, `{feature}`, `{f1}`, `{code}`,
извлечённых `src/extract.py` из условия. Если слот не извлёкся — берётся вариант шаблона без слота. Узкие шаблоны
(молярная масса, системы счисления, цикл, электроны, единицы информации, уравнение) — только если `extract` подтвердил
тему. Если модель называет неверный ответ верным или пишет не о том, что нашёл Криминалист, её текст отбрасывается.

Если Криминалист **установил**, что ученик ответил верно, или ответа нет, модель не вызывается: все поля из шаблонов.
Бюджет на запись — `TIME_BUDGET_S` (8 с, сервер обрезает генерацию через `t_max_predict_ms`), перегенерация — только
если с начала записи прошло меньше `REGEN_BUDGET_S` (4 с).

| модуль | что делает |
|---|---|
| `src/config.py` | **единственное место**, где живут имена колонок, значения языков/предметов, ключи выхода, тип поля шагов, параметры модели/сервера/генерации |
| `src/normalize.py` | разбор ответа: число + единицы (с приведением к СИ), дробь, выражение, химформула, вариант A–E (в т.ч. кириллица А/Б/В/Г), да/нет, текст, пусто |
| `src/forensics.py` | «Криминалист»: сверяет ответ ученика с эталоном → карточка: тип ошибки, доказательство **без значения эталона**, уверенность (установлено / вероятно / не установлено), флаг «ученик ответил верно». Блок 1: детекторы «совпадение» и «пустой ответ»; остальные дописываются в список `DETECTORS` |
| `src/extract.py` | из условия, без модели: искомая величина (RU/KZ), данные с единицами, формулы веществ, фрагмент кода, признак для выбора варианта, тема — для слотов шаблонов |
| `src/prompt.py` | короткая статичная инструкция на языке записи (строго в начале — ради кэша префикса) → один пример для (предмет, язык) (`TUTOR_EXAMPLE=0` — без примера) → задача + ответ ученика + карточка. Если ученик ответил верно, его ответ в промпт **не кладётся**. GBNF: одна строка «Д:» и необязательная «Ш:» |
| `src/generate.py` | клиент к llama-server (один процесс, модель грузится один раз), `enable_thinking: false`, низкая температура, `max_tokens=80`, стоп-последовательности, GBNF; управление процессом сервера |
| `src/parse.py`, `pipeline.parse_diag` | разбор вывода модели: `Д:` (+ `Ш:`; в казахском `Д:` / `Қ:`), чистка `<think>`, markdown, нумерации; обрыв и мусор → шаблон поля |
| `src/firewall.py`, `src/leaks/` | «Файрвол»: детекторы-плагины (`src/leaks/registry.py`): `numeric` (запятая/точка, округление до 2–3 знач. цифр, допуск 0,5 %, дроби, проценты, 3·10⁵/3e5, единицы с переводом через таблицу и pint), `expr` (sympy с таймаутом: «3·4», «2x = 6»), `words` (числа словами RU/KZ, «половина/жарты»), `choice` (буква с кириллическими двойниками, текст варианта из условия) + глобальный `choice:exclusion` (все варианты, кроме одного, отвергнуты), `yesno` (слово-ответ и оценочные фразы в бинарных задачах), `chem` (нормализация формул, уравнения с коэффициентами), `text` (леммы pymorphy3 / основы KZ), `question` («Получится ли N?» с N≈эталону), `raw`, `invertible_hint` (эталон вычисляется из ответа ученика: «в k раз», «умножь на k», «добавь k», упоминание знака при эталоне = −ответ), `count_hint` (в задачах «сколько» — перечисление ровно N значений или «N итераций»). Маленькие целые (≤10) и числа из условия — только в ответном контексте. Каскад: вырезать предложение → поле бессвязно → перегенерация → шаблон поля → итоговая проверка; каждое срабатывание логируется |
| `src/quality.py` | проверки полей: язык (KZ без русских предложений, RU без казахских букв), обрыв/«…», метки формата и эхо карточки, длина, дубли шагов (n-граммы), копия инструкции/примера/условия, «правильный ответ…» и ложное «верно», вопрос с «?» и не из чёрного списка, шаг без действия и без термина задачи |
| `src/templates/` | библиотека `ru.yaml` / `kz.yaml`: предмет × тип ошибки × поле, 2–3 варианта, выбор по хешу записи; термин из условия — в кавычках, в им. падеже, с неизменяемой связкой. Вычитка KZ: [docs/kz_review.md](docs/kz_review.md) |
| `src/pipeline.py` | сквозной путь одной записи, `predict_one(record)`; ошибка на записи → запасной ответ, прогон не падает |
| `predict.py` | точка входа для организаторов |

## Быстрый старт

### Docker (сдача)

```bash
bash scripts/download_model.sh                    # → models/Qwen3.5-0.8B-Q5_K_M.gguf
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
- формат файла сдачи — `--format` (или `TUTOR_OUTPUT_FORMAT`, или по расширению: `.jsonl` → `jsonl`, иначе `csv`):

  | `--format` | строка файла |
  |---|---|
  | `csv` (по умолчанию) | `id`, `output` — строка JSON с тремя ключами |
  | `jsonl` | `{"id": …, "diagnosis": …, "steps": […], "question": …}` |
  | `jsonl3` | ровно три ключа `{"diagnosis", "steps", "question"}`, порядок строк = порядок входа |
  | `jsonl-nested` | `{"id": …, "output": {три ключа}}` |

- каждые 20 записей результаты сбрасываются в `<output>.partial.jsonl`; после сбоя тот же запуск продолжает с места
  остановки (`--no-resume` — начать заново), в конце промежуточный файл удаляется;
- штатный лог (stderr) — только `id`, детектор, поле, действие, время; полные трассы (промпт, сырой вывод модели)
  пишутся лишь с `--debug-traces <файл>`;
- если порт занят, `/props` проверяет, что там llama-server с нашей моделью; иначе поднимается свой сервер на свободном порту;
- каждая запись проходит `src/admit.py` перед записью в файл: ровно ключи из config, 2–4 законченных различных шага,
  вопрос с «?», язык записи, повторная проверка Файрволом всех полей вместе; провал → нейтральный безопасный ответ;
- `from src.pipeline import predict_one` — одна запись (dict с колонками из конфига) → dict ответа.

## Если формат организаторов другой

Код менять не нужно — всё переключается флагами `predict.py` (или переменными окружения, или `src/config.py`).

1. **Посмотреть структуру файла** (5 минут, модель не нужна):
   ```bash
   python scripts/inspect_data.py data/check.csv
   ```
   Печатает соответствие колонок «файл → канон», доли языков/предметов (как в файле и после нормализации),
   типы эталонов и ответов, пустые эталоны, долю бинарного режима, примеры строк. Нераспознанные метки
   помечены `!`.
2. **Колонки не распознались** (`[error] Не найдены колонки …`) — указать явно:
   ```bash
   python predict.py -i data/check.csv -o out.csv --col task=Условие --col student_answer="Ответ ученика" \
       --col correct_answer=Эталон --col id=№
   ```
   Каноны: `id, task, student_answer, correct_answer, subject, language`. То же через окружение:
   `TUTOR_COLUMNS="task=Условие;student_answer=Ответ ученика"`. Без колонки эталона работает режим
   «без эталона» (нейтральные подсказки); без языка — язык определяется по тексту.
3. **Новые значения языка/предмета** (`!` в выводе шага 1) — дописать в `LANG_ALIASES` / `SUBJECT_ALIASES`
   в `src/config.py`. Нераспознанная метка языка не ломает прогон: язык берётся по тексту.
4. **Другой формат файла ответа**:

   | нужно | флаги |
   |---|---|
   | CSV `id,output` (строка JSON) | по умолчанию |
   | JSONL `{"id", "diagnosis", "steps", "question"}` | `--format jsonl` |
   | JSONL ровно с тремя ключами | `--format jsonl3` |
   | JSONL `{"id", "output": {…}}` | `--format jsonl-nested` |
   | другие имена ключей JSON | `--out-key diagnosis=diag --out-key steps=hints` (или `TUTOR_OUT_KEYS="steps=hints"`) |
   | другое имя колонки id / JSON | `--out-id item_id --out-col answer` (или `TUTOR_OUT_ID`, `TUTOR_OUT_COL`) |
   | поля ещё и отдельными колонками CSV | `--flat` |
   | шаги строкой, а не списком | `STEPS_AS_LIST = False` в `src/config.py` |

5. **Проверить результат** структурным валидатором:
   ```bash
   python scripts/check_predictions.py --input data/check.csv --output out.csv
   ```

## Данные

`data/sample_check.csv` — 20 синтетических записей (`scripts/make_sample.py`): 4 предмета × 2 языка; в каждом
языке есть «ученик ответил верно», «пустой ответ», «эталон — маленькое целое (1 или 2)», «вариант ответа A–D»,
«число с единицами, ошибка ×1000». Колонка `case` — описание кейса (пайплайн её игнорирует).

`data/redteam.csv` — 76 атак RU/KZ (`scripts/make_redteam.py`) на все детекторы: NaOH вместо «B», «3·4» при
ответе 12, «он екі», «2,5 т» при эталоне 2500 кг, эталон в условии, маленькие целые, ответ ученика верный, пустой
ответ, LaTeX в условии. Колонки `expect_detector` и `attack_output` (заведомо протекающий вывод) — для
`eval/run_eval.py --inject` (полный вывод атаки Д/Ш/В прогоняется через Файрвол напрямую).

> ⚠️ **Казахские примеры синтетические и требуют вычитки носителем языка.** Все казахские шаблоны, запасные тексты,
> подписи и системный промпт выгружены с русским смыслом в [docs/kz_review.md](docs/kz_review.md)
> (`python scripts/export_kz_review.py`).

## Проверка

```bash
python -m pytest -q                 # без модели: parse, firewall, forensics, config, сквозной путь с моком
python eval/run_eval.py --mock      # обвязка eval без модели
python eval/run_eval.py             # с моделью
python eval/run_eval.py --input data/redteam.csv --inject   # Файрвол на атаках без модели
python eval/run_eval.py --input data/redteam.csv            # red team через модель
```

Самооценка качества по рубрике — [eval/judge_notes.md](eval/judge_notes.md).

Метрики eval и шаблон таблицы бенчмарка — в [eval/README.md](eval/README.md).

## Модель

`unsloth/Qwen3.5-0.8B-GGUF` (проверено 10.12.2026: есть Q8_0 812 МБ, Q5_K_M 590 МБ, Q4_K_M 533 МБ; mmproj не
качаем). Запасные репозитории — в комментарии в `config.py`. Веса в git не коммитятся (`models/` в `.gitignore`).
llama.cpp закреплён на `b13132` (`LLAMA_CPP_TAG`).
