# syntax=docker/dockerfile:1
# Образ для сдачи: llama.cpp (CPU, AVX2, без -march=native) + пайплайн + модель.
# Инференс работает при --network none: всё нужное внутри образа.
#
#   bash scripts/download_model.sh                       # models/Qwen3.5-0.8B-Q5_K_M.gguf
#   docker build -f docker/Dockerfile -t airgap-tutor .
#   docker run --rm --cpus=4 -m 8g --network none -v "$PWD/data:/data" airgap-tutor \
#       --input /data/sample_check.csv --output /data/predictions.csv

ARG LLAMA_CPP_TAG=b13132

FROM debian:bookworm-slim AS build
ARG LLAMA_CPP_TAG
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY scripts/build_llama.sh scripts/build_llama.sh
RUN LLAMA_CPP_TAG=${LLAMA_CPP_TAG} LLAMA_DIR=/build/llama.cpp bash scripts/build_llama.sh

FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /build/llama.cpp/build/bin/llama-server /build/llama.cpp/build/bin/llama-bench /app/bin/
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY eval/ eval/
COPY scripts/ scripts/
COPY tests/ tests/
COPY data/ data/
COPY predict.py .

ARG MODEL_FILE=Qwen3.5-0.8B-Q5_K_M.gguf
COPY models/${MODEL_FILE} /app/models/${MODEL_FILE}
ENV LLAMA_SERVER=/app/bin/llama-server \
    LLAMA_BENCH=/app/bin/llama-bench \
    TUTOR_MODEL=/app/models/${MODEL_FILE} \
    TUTOR_THREADS=4 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

ENTRYPOINT ["python", "predict.py"]
CMD ["--input", "/data/input.csv", "--output", "/data/output.csv"]
