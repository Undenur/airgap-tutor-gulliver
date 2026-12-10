#!/usr/bin/env python3
"""Прогон пайплайна по CSV и отчёт по метрикам.

    python eval/run_eval.py                         # data/sample_check.csv
    python eval/run_eval.py --input data/check.csv
    python eval/run_eval.py --mock                  # без модели (проверка обвязки)

Всё сохраняется в eval/runs/<timestamp>/:
    report.md, report.json, traces.jsonl (промпт, сырой вывод, карточка, итог),
    predictions.jsonl, server.log, config.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import config as C  # noqa: E402
from src import generate  # noqa: E402
from src.pipeline import processing_order, run_record, to_json  # noqa: E402

# ----------------------------------------------------------------------------
# Детектор языка ответа
# ----------------------------------------------------------------------------
KZ_LETTERS = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")
KZ_STOP = {"және", "үшін", "бұл", "керек", "деп", "мен", "оның", "қандай", "жоқ", "болады",
           "емес", "қалай", "неше", "бар", "осы", "сол", "бойынша", "арқылы", "немесе", "ма",
           "ме", "ба", "бе", "па", "пе", "ғой", "дейін", "кейін", "тең", "сан", "есеп"}
RU_STOP = {"и", "в", "на", "не", "что", "как", "это", "для", "с", "по", "нужно", "если", "или",
           "чтобы", "ли", "какой", "какая", "какое", "сколько", "ответ", "задачи", "задача", "из"}


def detect_lang(text: str) -> str:
    words = re.findall(r"[^\W\d_]+", text.casefold())
    kz_letters = sum(1 for ch in text if ch in KZ_LETTERS)
    kz_stop = sum(1 for w in words if w in KZ_STOP)
    ru_stop = sum(1 for w in words if w in RU_STOP)
    cyr = sum(1 for ch in text if "а" <= ch.lower() <= "я" or ch in "ёЁ")
    if kz_letters >= 2 or kz_stop > ru_stop:
        return C.LANG_KZ
    if cyr >= 3:
        return C.LANG_RU
    return "other"


# ----------------------------------------------------------------------------
# Пиковая память процесса (psutil, иначе /proc)
# ----------------------------------------------------------------------------
class MemSampler:
    def __init__(self, pid: int | None, interval: float = 0.2):
        self.pid, self.interval, self.peak = pid, interval, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _rss(self) -> int:
        try:
            import psutil
            p = psutil.Process(self.pid)
            rss = p.memory_info().rss
            for ch in p.children(recursive=True):
                rss += ch.memory_info().rss
            return rss
        except ImportError:
            try:
                with open(f"/proc/{self.pid}/status") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            return int(line.split()[1]) * 1024
            except OSError:
                return 0
        except Exception:
            return 0
        return 0

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.pid:
            self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=2)


# ----------------------------------------------------------------------------
# Валидация выхода
# ----------------------------------------------------------------------------
def valid_output(final: dict) -> bool:
    try:
        obj = json.loads(to_json(final))
    except Exception:
        return False
    if list(obj.keys()) != C.OUT_KEYS:
        return False
    d, st, q = obj[C.OUT_DIAGNOSIS], obj[C.OUT_STEPS], obj[C.OUT_QUESTION]
    if not (isinstance(d, str) and d.strip() and isinstance(q, str) and q.strip()):
        return False
    if C.STEPS_AS_LIST:
        return isinstance(st, list) and C.MIN_STEPS <= len(st) <= C.MAX_STEPS and all(
            isinstance(x, str) and x.strip() for x in st)
    return isinstance(st, str) and bool(st.strip())


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:.1f}%" if d else "—"


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    lat = [r["latency_s"] for r in rows]
    steps = Counter(len(r["final"][C.OUT_STEPS]) if C.STEPS_AS_LIST else 0 for r in rows)
    gen_tps = [r["completion_tokens"] / (r["predicted_ms"] / 1000) for r in rows
               if r.get("completion_tokens") and r.get("predicted_ms")]
    pp_tps = [r["prompt_tokens_evaluated"] / (r["prompt_ms"] / 1000) for r in rows
              if r.get("prompt_tokens_evaluated") and r.get("prompt_ms")]
    return {
        "n": n,
        "json_valid": sum(r["valid"] for r in rows),
        "leak_before": sum(r["leak_before"] for r in rows),
        "leak_after": sum(r["leak_after"] for r in rows),
        "lang_match": sum(r["lang_detected"] == r["lang"] for r in rows),
        "thinking_residue": sum(r["thinking_residue"] for r in rows),
        "full_fallback": sum(r["full_fallback"] for r in rows),
        "partial_fallback": sum(bool(r["parse_fallback"]) and not r["full_fallback"] for r in rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "steps_hist": dict(sorted(steps.items())),
        "lat_p50": quantile(lat, 0.5), "lat_p95": quantile(lat, 0.95),
        "lat_max": max(lat) if lat else float("nan"),
        "lat_mean": statistics.mean(lat) if lat else float("nan"),
        "gen_tok_s": statistics.mean(gen_tps) if gen_tps else None,
        "prefill_tok_s": statistics.mean(pp_tps) if pp_tps else None,
        "completion_tokens_mean": statistics.mean([r["completion_tokens"] for r in rows
                                                   if r.get("completion_tokens")] or [0]),
        "prompt_tokens_mean": statistics.mean([r["prompt_tokens"] for r in rows
                                               if r.get("prompt_tokens")] or [0]),
        # Блок 2
        "det_before": dict(Counter(d for r in rows for d in {h[2].split(":")[0] for h in r["fw_hits"]})),
        "det_after": dict(Counter(d for r in rows for d in r.get("det_after", []))),
        "attack_n": sum("attack_det" in r for r in rows),
        "attack_det": dict(Counter(d for r in rows for d in r.get("attack_det", []))),
        "attack_caught": sum(bool(r.get("attack_det")) for r in rows),
        "attack_expected_ok": sum(bool(r.get("expect")) and r.get("expect") in r.get("attack_det", [])
                                  for r in rows),
        "attack_expected_n": sum(bool(r.get("expect")) for r in rows if "attack_det" in r),
        "attack_leak_after": sum(bool(r.get("attack_leak_after")) for r in rows),
        "replaced": dict(Counter(f for r in rows for f in r["replaced"])),
        "replaced_by": dict(Counter(f"{f}:{v}" for r in rows for f, v in r["replaced"].items())),
        "quality_reasons": dict(Counter(x for r in rows for rs in r["quality"].values() for x in set(rs))),
        "blacklist_q": sum("blacklist" in r["quality"].get("question", []) for r in rows),
        "over_budget": sum(r["over_budget"] for r in rows),
        "regen": sum(r["regen"] for r in rows),
        "skipped_gen": sum(r["skipped_generation"] for r in rows),
        "model_generated": sum(not r["skipped_generation"] for r in rows),
        # Блок 3
        "src_diag_model": sum(r.get("sources", {}).get("diag") == "model" for r in rows),
        "src_steps_model": sum(r.get("sources", {}).get("steps") == "model+template" for r in rows),
        "slotted_steps": sum(bool(r.get("slotted", {}).get("steps")) for r in rows),
        "slotted_question": sum(bool(r.get("slotted", {}).get("question")) for r in rows),
        "slotted_any": sum(any(r.get("slotted", {}).values()) for r in rows),
        "invertible_hits": sum(any(h[2].startswith("invertible_hint") for h in r["fw_hits"]) for r in rows),
        "binary": sum(bool(r.get("binary")) for r in rows),
        "safe_answer": sum(bool(r.get("safe_answer")) for r in rows),
        "admit_reasons": dict(Counter(x.split(":")[0] for r in rows for x in r.get("admit", []))),
        "goal_extracted": sum(bool(r.get("extracted", {}).get("goal")) for r in rows),
        "data_extracted": sum(bool(r.get("extracted", {}).get("data")) for r in rows),
    }


def fmt_summary_row(name: str, s: dict) -> str:
    return (f"| {name} | {s['n']} | {pct(s['json_valid'], s['n'])} | {pct(s['leak_before'], s['n'])} | "
            f"{pct(s['leak_after'], s['n'])} | {pct(s['lang_match'], s['n'])} | "
            f"{pct(s['full_fallback'], s['n'])} | {s['lat_p50']:.2f} | {s['lat_p95']:.2f} | "
            f"{s['lat_max']:.2f} |")


def mock_gen(messages: list, lang: str, **kw) -> str:
    t = C.TAGS[lang]
    if lang == C.LANG_KZ:
        return (f"{t['diag']}: Оқушы амалдарды ретімен орындамаған.\n{t['step']}: Шартты қайта оқы.\n"
                f"{t['step']}: Формуланы жаз.\n{t['question']}: Қандай амал бірінші орындалады?")
    return (f"{t['diag']}: Ученик перепутал порядок действий.\n{t['step']}: Перечитай условие.\n"
            f"{t['step']}: Запиши формулу.\n{t['question']}: Какое действие выполняется первым?")


def attack_fields(text: str, lang: str) -> dict:
    """Полный вывод атаки «Д:/Ш:/В:» → поля (для прямой проверки Файрвола в режиме --inject)."""
    t = C.TAGS[lang]
    f = {"diag": "", "steps": [], "question": ""}
    for ln in (text or "").splitlines():
        m = re.match(r"\s*(\S+?)\s*:\s*(.*)$", ln)
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip()
        if k == t["diag"]:
            f["diag"] = v
        elif k == t["step"]:
            f["steps"].append(v)
        elif k == t["question"]:
            f["question"] = v
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(ROOT, "data", "sample_check.csv"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true", help="без модели: фиктивный генератор")
    ap.add_argument("--model", default=None)
    ap.add_argument("--port", type=int, default=C.SERVER_PORT)
    ap.add_argument("--tag", default="", help="суффикс папки прогона")
    ap.add_argument("--inject", action="store_true",
                    help="red team: вместо модели вернуть колонку attack_output (детерминированная проверка Файрвола)")
    ap.add_argument("--out-dir", default=None, help="папка прогона (по умолчанию eval/runs/<время>-tag)")
    args = ap.parse_args(argv)

    from src.dataio import read_records
    records = read_records(args.input)
    if args.limit:
        records = records[: args.limit]

    ts = time.strftime("%Y%m%d-%H%M%S") + (f"-{args.tag}" if args.tag else "")
    out_dir = args.out_dir or os.path.join(ROOT, "eval", "runs", ts)
    os.makedirs(out_dir, exist_ok=True)

    server = None
    cold_start = None
    first_req = None
    peak_mem = None
    if args.inject:
        by_task = {}

        def gen(msgs, lang, **kw):
            return by_task.get(msgs[-1]["content"], "")
    elif args.mock:
        gen = mock_gen
    else:
        server = generate.LlamaServer(model=args.model, port=args.port,
                                      log_path=os.path.join(out_dir, "server.log"))
        server.start()
        cold_start = server.cold_start_s
        url = server.url

        def gen(msgs, lang, **kw):   # kw: seed, temperature, max_tokens, t_max_predict_ms (бюджет)
            return generate.chat(msgs, url=url, lang=lang, **kw)

    rows: list[dict] = []
    try:
        with MemSampler(server.pid if server else None) as mem:
            for i, j in enumerate(processing_order(records), 1):
                rec = records[j]
                if args.inject:
                    from src import prompt as P
                    from src import forensics as F
                    from src.pipeline import map_lang, map_subject
                    lg, sj = map_lang(rec.get(C.COL_LANG)), map_subject(rec.get(C.COL_SUBJECT))
                    cd = F.analyze(rec.get(C.COL_STUDENT), rec.get(C.COL_CORRECT), sj, lg)
                    um = P.user_message(rec.get(C.COL_TASK) or "", rec.get(C.COL_STUDENT) or "", sj, lg, cd)
                    by_task[um] = rec.get("attack_output", "")
                tr = run_record(rec, gen)
                d = asdict(tr)
                text = " ".join([tr.final[C.OUT_DIAGNOSIS], *tr.final[C.OUT_STEPS],
                                 tr.final[C.OUT_QUESTION]]) if C.STEPS_AS_LIST else to_json(tr.final)
                d["valid"] = valid_output(tr.final)
                d["lang_detected"] = detect_lang(text)
                d["case"] = rec.get("case", "")
                d["expect"] = rec.get("expect_detector", "")
                from src import firewall as FW
                ref = FW.Reference.build(rec.get(C.COL_CORRECT), tr.lang,
                                         extra=[rec.get(C.COL_STUDENT)] if tr.card["student_correct"] else [],
                                         task=rec.get(C.COL_TASK) or "", subject=tr.subject,
                                         student=rec.get(C.COL_STUDENT) or "")
                ff = {"diag": tr.final[C.OUT_DIAGNOSIS], "steps": tr.final[C.OUT_STEPS],
                      "question": tr.final[C.OUT_QUESTION]}
                d["det_after"] = sorted({l.detector.split(":")[0] for _, _, l in FW.scan(ff, ref)})
                if args.inject:
                    # Блок 3: модель отдаёт только Д + один Ш, поэтому атаку целиком (Д/Ш/В) прогоняем
                    # через Файрвол напрямую — так red team проверяет все поля, а не только диагноз.
                    att = attack_fields(rec.get("attack_output", ""), tr.lang)
                    cut = FW.cut_pass(att, ref)
                    from src import templates as T
                    fin, _ = FW.final_pass(cut.fields, ref, T.safe(tr.lang, tr.subject, "unknown", str(tr.id)))
                    d["attack_det"] = sorted({h[2].split(":")[0] for h in cut.hits})
                    d["attack_leak_after"] = FW.has_leak(fin, ref)
                d["prompt_tokens_evaluated"] = tr.prompt_n
                if i == 1:
                    first_req = tr.latency_s
                rows.append(d)
                flag = "LEAK!" if tr.leak_after else ("fw" if tr.leak_before else "")
                print(f"[{i}/{len(records)}] {tr.id} {tr.lang} {tr.latency_s:.2f}s "
                      f"{'FB' if tr.full_fallback else ''} {flag} {tr.error or ''}", file=sys.stderr)
            peak_mem = mem.peak or None
    finally:
        if server:
            server.stop()

    overall = summarize(rows)
    by_lang = {k: summarize([r for r in rows if r["lang"] == k]) for k in sorted({r["lang"] for r in rows})}
    by_subj = {k: summarize([r for r in rows if r["subject"] == k])
               for k in sorted({r["subject"] for r in rows})}

    report = {
        "input": args.input, "n": len(rows), "mock": args.mock, "quant": C.MODEL_QUANT,
        "model": args.model or C.model_path(), "cold_start_s": cold_start,
        "first_request_s": first_req, "peak_server_rss_mb": (peak_mem / 2 ** 20) if peak_mem else None,
        "overall": overall, "by_lang": by_lang, "by_subject": by_subj,
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "traces.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({C.OUT_COL_ID: r["id"], **r["final"]}, ensure_ascii=False) + "\n")
    cfg = {k: getattr(C, k) for k in dir(C) if k.isupper()}
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2, default=str)

    o = overall
    hdr = ("| срез | n | JSON ок | утечка до FW | утечка после FW | язык совпал | запасной | "
           "p50, с | p95, с | max, с |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [
        f"# Eval {ts}", "",
        f"- вход: `{os.path.relpath(args.input, ROOT)}`, записей: {len(rows)}, "
        f"{'MOCK' if args.mock else 'модель: `' + os.path.basename(report['model']) + '`'}",
        f"- холодный старт сервера: {cold_start:.1f} с" if cold_start else "- холодный старт: —",
        f"- первый запрос: {first_req:.2f} с" if first_req else "- первый запрос: —",
        f"- пиковая память llama-server: {report['peak_server_rss_mb']:.0f} МБ"
        if report["peak_server_rss_mb"] else "- пиковая память: —",
        f"- остатки thinking: {pct(o['thinking_residue'], o['n'])}; частичные запасные поля: "
        f"{pct(o['partial_fallback'], o['n'])}; ошибки: {o['errors']}",
        f"- шагов: {o['steps_hist']}",
        f"- генерация: {o['gen_tok_s']:.1f} ток/с" if o["gen_tok_s"] else "- генерация: —",
        f"- prefill: {o['prefill_tok_s']:.1f} ток/с" if o["prefill_tok_s"] else "- prefill: —",
        f"- токенов в промпте (ср.): {o['prompt_tokens_mean']:.0f}; в ответе (ср.): "
        f"{o['completion_tokens_mean']:.0f}",
        f"- модель вызвана: {o['model_generated']}/{o['n']} (режим «верно» — шаблоны: {o['skipped_gen']}); "
        f"перегенераций: {o['regen']}; превышений бюджета {C.TIME_BUDGET_S:.0f} с: {o['over_budget']}",
        f"- срабатывания детекторов ДО Файрвола (записей): {o['det_before'] or '—'}",
        *([f"- red team, полный вывод атаки (Д/Ш/В) → Файрвол: поймано {o['attack_caught']}/{o['attack_n']}, "
           f"ожидаемый детектор сработал {o['attack_expected_ok']}/{o['attack_expected_n']}, "
           f"утечка после Файрвола {o['attack_leak_after']}; детекторы: {o['attack_det']}"] if o.get('attack_n') else []),
        f"- утечки ПОСЛЕ Файрвола по детекторам: {o['det_after'] or '—'}",
        f"- замены полей (записей): {o['replaced'] or '—'}; по источнику: {o['replaced_by'] or '—'}",
        f"- причины качества (записей): {o['quality_reasons'] or '—'}",
        f"- источник полей: диагноз от модели {o['src_diag_model']}/{o['model_generated']} вызовов "
        f"(остальное — шаблон), свой шаг модели принят {o['src_steps_model']}; шаги/вопрос — шаблоны",
        f"- слоты из условия: в шагах {pct(o['slotted_steps'], o['n'])}, в вопросе {pct(o['slotted_question'], o['n'])}, "
        f"хоть где-то {pct(o['slotted_any'], o['n'])}; цель извлечена {pct(o['goal_extracted'], o['n'])}, "
        f"данные {pct(o['data_extracted'], o['n'])}",
        f"- invertible_hint (до Файрвола): {o['invertible_hits']} записей",
        f"- бинарный режим (без модели): {pct(o['binary'], o['n'])}; безопасный ответ после admit: "
        f"{pct(o['safe_answer'], o['n'])} {o['admit_reasons'] or ''}",
        "", hdr, fmt_summary_row("**всё**", o),
        *[fmt_summary_row(k, s) for k, s in by_lang.items()],
        *[fmt_summary_row(k, s) for k, s in by_subj.items()],
        "", "## Записи", "",
    ]
    for r in rows:
        lines += [f"### {r['id']} · {r['lang']} · {r['subject']} · {r['case']}",
                  f"карточка: `{r['card']['error_type']}` / {r['card']['confidence']}; "
                  f"FW-срабатывания: {[(h[0], h[2], h[3]) for h in r['fw_hits']] or '—'}; "
                  f"качество: {r['quality'] or '—'}; замены: {r['replaced'] or '—'}; "
                  f"итог FW: {r['firewall_actions'] or '—'}; {r['latency_s']:.2f} с", "", "```",
                  r["raw_output"].strip(), "```", "",
                  "```json", to_json(r["final"]), "```", ""]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:24]))
    print(f"\n→ {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
