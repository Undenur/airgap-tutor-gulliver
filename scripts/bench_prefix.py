#!/usr/bin/env python3
"""Замер одной квантизации через llama-server:

1) кэш префикса: запрос A, затем B с тем же system-префиксом и другим
   хвостом, затем снова A. Смотрим timings.prompt_n — сколько токенов
   промпта сервер реально пересчитал. Если кэш работает (у гибридной
   Gated DeltaNet + attention это не гарантировано), prompt_n(B) ≈ длина хвоста.
2) время на запись по CSV (полный пайплайн), токены/с prefill и генерации.

    python scripts/bench_prefix.py --quant Q4_K_M --limit 20 --out eval/runs/bench-x/Q4_K_M.json
    python scripts/bench_prefix.py --table eval/runs/bench-x      # сводная таблица
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config as C  # noqa: E402
from src import forensics, generate, prompt  # noqa: E402
from src.pipeline import run_record  # noqa: E402


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def prefix_test(url: str, lang: str) -> dict:
    card = forensics.analyze("5", "2", lang=lang)
    a = prompt.build_messages("Решите уравнение 2x + 3 = 7.", "5", C.SUBJ_MATH, lang, card)
    b = prompt.build_messages("Найдите площадь прямоугольника со сторонами 4 см и 6 см.", "20 см²",
                              C.SUBJ_MATH, lang, card)
    out = {}
    for name, msgs in (("A_cold", a), ("B_same_prefix", b), ("A_repeat", a)):
        r = generate.chat(msgs, url=url, lang=lang, max_tokens=8)
        out[name] = {"prompt_tokens": r.prompt_tokens, "prompt_n_evaluated": r.prompt_n,
                     "cache_n": r.cached_tokens, "prompt_ms": r.prompt_ms, "latency_s": r.latency_s}
    sys_tokens = None
    try:
        _, body = generate._http("POST", url + "/tokenize", {"content": prompt.SYSTEM[lang]})
        sys_tokens = len(body.get("tokens", []))
    except Exception:
        pass
    b_ = out["B_same_prefix"]
    reused = (b_["prompt_n_evaluated"] is not None and b_["prompt_tokens"]
              and b_["prompt_n_evaluated"] < 0.8 * b_["prompt_tokens"])
    out["system_prompt_tokens"] = sys_tokens
    out["prefix_reused"] = bool(reused)
    return out


def run(args) -> dict:
    model = C.model_path(args.quant)
    with open(args.input, encoding=C.CSV_ENCODING, newline="") as f:
        records = list(csv.DictReader(f))[: args.limit or None]
    log = (args.out[:-5] if args.out else os.path.join(ROOT, "eval", "runs", "bench")) + ".server.log"
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    srv = generate.LlamaServer(model=model, port=args.port, log_path=log)
    t0 = time.perf_counter()
    srv.start()
    if not srv.owned:
        print("ВНИМАНИЕ: на порту уже работает чужой сервер — замер не для этой квантизации",
              file=sys.stderr)
    cold = srv.cold_start_s if srv.cold_start_s is not None else time.perf_counter() - t0
    try:
        pref = {lang: prefix_test(srv.url, lang) for lang in (C.LANG_RU, C.LANG_KZ)}
        lat, pp, tg, ntok = [], [], [], []
        for r in records:
            tr = run_record(r, lambda m, lang: generate.chat(m, url=srv.url, lang=lang))
            lat.append(tr.latency_s)
            if tr.prompt_n and tr.prompt_ms:
                pp.append(tr.prompt_n / (tr.prompt_ms / 1000))
            if tr.completion_tokens and tr.predicted_ms:
                tg.append(tr.completion_tokens / (tr.predicted_ms / 1000))
                ntok.append(tr.completion_tokens)
    finally:
        srv.stop()
    res = {
        "quant": args.quant, "model": os.path.basename(model),
        "size_mb": os.path.getsize(model) / 2 ** 20, "threads": C.SERVER_THREADS,
        "cold_start_s": cold, "n": len(lat),
        "lat_mean": statistics.mean(lat), "lat_p50": q(lat, .5), "lat_p95": q(lat, .95), "lat_max": max(lat),
        "prefill_tok_s": statistics.mean(pp) if pp else None,
        "gen_tok_s": statistics.mean(tg) if tg else None,
        "gen_tokens_mean": statistics.mean(ntok) if ntok else None,
        "prefix": pref,
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return res


def table(d: str) -> str:
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "*.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if "quant" not in r:
            continue
        pr = r["prefix"]
        def pf(lang):
            x = pr[lang]
            return (f"{x['A_cold']['prompt_n_evaluated']}→{x['B_same_prefix']['prompt_n_evaluated']}"
                    f"→{x['A_repeat']['prompt_n_evaluated']} "
                    f"({'да' if x['prefix_reused'] else 'нет'})")
        rows.append(
            f"| {r['quant']} | {r['size_mb']:.0f} | {r['prefill_tok_s'] or 0:.0f} | {r['gen_tok_s'] or 0:.1f} | "
            f"{r['lat_mean']:.2f} | {r['lat_p50']:.2f} | {r['lat_p95']:.2f} | {r['lat_max']:.2f} | "
            f"{r['cold_start_s']:.1f} | {pf('RU')} | {pf('KZ')} |")
    hdr = ("| квант | МБ | prefill ток/с | gen ток/с | с/запись ср. | p50 | p95 | max | холодный старт, с | "
           "кэш RU: A→B→A (пересчитано ток.) | кэш KZ |\n|---|---|---|---|---|---|---|---|---|---|---|")
    return hdr + "\n" + "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quant", default=C.MODEL_QUANT)
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "sample_check.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", default=None)
    ap.add_argument("--table", default=None, help="папка с *.json → markdown-таблица")
    args = ap.parse_args()
    if args.table:
        t = table(args.table)
        print(t)
        with open(os.path.join(args.table, "summary.md"), "w", encoding="utf-8") as f:
            f.write(t + "\n")
        return
    run(args)


if __name__ == "__main__":
    main()
