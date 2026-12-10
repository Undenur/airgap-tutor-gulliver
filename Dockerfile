# Образ для сдачи по ТЗ организаторов: HTTP-сервис POST /tutor на базовом образе хакатона.
# В базовом образе уже есть llama.cpp (CPU, закреплённая версия), Python и базовая модель
# Qwen3.5-0.8B (/opt/models/base.gguf). Наша модель — models/model.gguf из релиза репозитория
# (Qwen3.5-0.8B Q5_K_M, см. README и kaggle/). Без неё запускается базовая модель образа.
#
#   make docker-build && make docker-run      # сервис на :8000
#   make docker-bench                         # BENCH_REPORT.md на data/check.csv
ARG BASE_IMAGE=ghcr.io/pavlentiyys/ai-hackathon-base:latest
FROM ${BASE_IMAGE}

WORKDIR /srv/tutor
COPY requirements.txt .
RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY prompts/ prompts/
COPY data/train.csv data/train.csv
COPY models/ models/
COPY docker/entrypoint.sh /entrypoint.sh
# байткод заранее: при официальном запуске файловая система только для чтения
RUN chmod +x /entrypoint.sh \
 && python3 -m compileall -q src app \
 && python3 -c "import app.server"

ENV MODEL_PATH=/srv/tutor/models/model.gguf \
    LLAMA_SERVER=llama-server \
    TUTOR_THREADS=4 \
    TUTOR_PORT=8081 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
