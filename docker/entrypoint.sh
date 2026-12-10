#!/usr/bin/env bash
# Сервис репетитора на :8000. llama-server с моделью поднимает сам сервис при старте
# (app/server.py): модель из MODEL_PATH, если файла нет — базовая модель образа.
# uvicorn начинает принимать запросы только после загрузки модели.
set -euo pipefail
cd /srv/tutor
exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
