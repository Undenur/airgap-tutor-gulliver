"""HTTP-сервис по контракту ТЗ организаторов: POST /tutor → {diagnosis, hint_steps, check_question}.

Тонкая обёртка над тем же пайплайном, что и predict.py (src/): одна запись = одна строка CSV.
llama-server запускается один раз при старте (модель — MODEL_PATH, иначе базовая модель образа)
и держится до остановки сервиса. Записи обрабатываются строго по одной (лок): так же, как
в predict.py, и так время ответа не зависит от параллельных запросов.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

from fastapi import FastAPI
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import admit as admit_mod  # noqa: E402
from src import config as C  # noqa: E402
from src import generate  # noqa: E402
from src.dataio import parse_text  # noqa: E402
from src.pipeline import run_record  # noqa: E402

# имена ключей ответа по ТЗ (внутри пайплайна — diagnosis/steps/question)
API_KEYS = {C.OUT_DIAGNOSIS: "diagnosis", C.OUT_STEPS: "hint_steps", C.OUT_QUESTION: "check_question"}

_state: dict = {"srv": None, "gen": None}
_lock = threading.Lock()


def _model_path() -> str:
    """models/model.gguf команды (MODEL_PATH); если его нет — базовая модель образа."""
    for p in (os.environ.get("MODEL_PATH"), os.environ.get("TUTOR_MODEL"),
              os.environ.get("BASE_MODEL_PATH")):
        if p and os.path.isfile(p):
            return p
    return C.model_path()


def _start() -> None:
    model = _model_path()
    print(f"[server] модель {model}", file=sys.stderr, flush=True)
    srv = generate.LlamaServer(model=model, port=C.SERVER_PORT).start()
    if srv.cold_start_s is not None:
        print(f"[server] llama-server готов за {srv.cold_start_s:.1f} c", file=sys.stderr, flush=True)
    url = srv.url

    def gen(msgs, lang, **kw):
        return generate.chat(msgs, url=url, lang=lang, **kw)

    _state.update(srv=srv, gen=gen)


@asynccontextmanager
async def lifespan(_app):
    # uvicorn начинает принимать запросы только после загрузки модели
    _start()
    try:
        yield
    finally:
        if _state["srv"] is not None:
            _state["srv"].stop()


app = FastAPI(title="Airgap Tutor", lifespan=lifespan)


class TutorRequest(BaseModel):
    id: Optional[Union[str, int]] = None
    subject: str = ""
    language: str = ""
    task: str = ""
    correct_answer: str = ""
    student_answer: str = ""


def answer_record(row: dict, gen) -> dict:
    """Строка CSV (dict) → допущенный ответ в ключах ТЗ. Никогда не бросает исключений."""
    record = parse_text(json.dumps(row, ensure_ascii=False), ".json")[0]
    try:
        tr = run_record(record, gen)
        out = admit_mod.admit(record, tr.final)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] {record.get(C.COL_ID)}: {type(e).__name__} → безопасный ответ",
              file=sys.stderr, flush=True)
        out = admit_mod.safe_answer(record)
    res = {API_KEYS[k]: out[k] for k in C.OUT_KEYS}
    steps = res["hint_steps"]
    if isinstance(steps, str):
        res["hint_steps"] = [s.strip() for s in steps.split(C.STEPS_JOINER) if s.strip()]
    return res


@app.get("/health")
def health():
    return {"status": "ok" if _state["gen"] is not None else "loading"}


@app.post("/tutor")
def tutor(req: TutorRequest):
    row = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    if row.get("id") is None:
        row["id"] = ""
    with _lock:
        return answer_record(row, _state["gen"])
