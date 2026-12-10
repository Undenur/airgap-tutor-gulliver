"""Выгрузка всех казахских текстов (шаблоны, запасные ответы, системный промпт, подписи)
в docs/kz_review.md: таблица id | текст KZ | смысл по-русски — для вычитки носителем.
Русский смысл берётся из параллельной позиции ru.yaml / RU-версии того же объекта."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import re  # noqa: E402
from collections import OrderedDict  # noqa: E402
from src import config as C, fallbacks, pipeline, prompt, quality, templates  # noqa: E402

RU, KZ = C.LANG_RU, C.LANG_KZ


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", "<br>")


def walk(d, path=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from walk(v, path + (k,))
    else:
        yield path, d


def rows():
    ru = dict(walk(templates.load(RU)))
    for path, kz_vals in walk(templates.load(KZ)):
        ru_vals = ru.get(path, [])
        for i, kv in enumerate(kz_vals):
            rv = ru_vals[i] if i < len(ru_vals) else ""
            if isinstance(kv, list):
                for j, s in enumerate(kv):
                    yield (f"tpl.{'.'.join(path)}.{i + 1}.{j + 1}", s, rv[j] if isinstance(rv, list) and j < len(rv) else "")
            else:
                yield f"tpl.{'.'.join(path)}.{i + 1}", kv, rv
    for mode in ("wrong", "empty", "correct"):
        k, r = fallbacks.get(KZ, mode), fallbacks.get(RU, mode)
        yield f"fallback.{mode}.diagnosis", k["diag"], r["diag"]
        for j, (a, b) in enumerate(zip(k["steps"], r["steps"])):
            yield f"fallback.{mode}.step{j + 1}", a, b
        yield f"fallback.{mode}.question", k["question"], r["question"]
    for key in ("wrong", "unknown", "neutral"):
        yield f"diag_prefix.{key}", pipeline.PREFIX[KZ][key], pipeline.PREFIX[RU][key]
    kz_ex = [(k, e) for k, e in prompt._EX.items() if k[1] == KZ]
    for (subj, _), e in kz_ex:
        r = prompt._EX[(subj, RU)]
        for j, name in ((0, "task"), (3, "diag"), (4, "step")):
            yield f"example.{subj}.{name}", e[j], r[j]
    for key, kv in prompt.LABELS[KZ].items():
        yield f"prompt.label.{key}", kv, prompt.LABELS[RU][key]
    for i, (a, b) in enumerate(zip(quality.BLACKLIST_EXTRA[KZ], quality.BLACKLIST_EXTRA[RU])):
        yield f"blacklist.{i + 1}", a, b


SLOT_RE = re.compile(r"\{(goal|d1|d2|feature|f1|code|term)\}\s*([^\s,.?]+(?:\s+[^\s,.?{]+)?)?")


def main():
    out = os.path.join(C.ROOT, "docs", "kz_review.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    groups: "OrderedDict[str, dict]" = OrderedDict()
    for rid, kz, ru in rows():
        g = groups.setdefault(kz, {"ids": [], "ru": ru})
        g["ids"].append(rid)
    conn = OrderedDict()
    for kz in groups:
        for m in SLOT_RE.finditer(kz):
            conn.setdefault(m.group(1), set()).add((m.group(2) or "").strip())
    lines = ["# Казахские тексты на вычитку носителем", "",
             "Сгенерировано `scripts/export_kz_review.py` — не править вручную, правки вносить в "
             "`src/templates/kz.yaml`, `src/fallbacks.py`, `src/prompt.py`, `src/pipeline.py` (префиксы диагноза).",
             "Одинаковые тексты сгруппированы: одна строка — все места, где она используется.",
             "Цифр, множителей («k есе») и направления в шаблонах быть не должно.", "",
             "## 1. Слоты и несклоняемые связки", "",
             "Слоты подставляются из условия задачи в кавычках \"…\" без склонения; падеж несёт связка после кавычек. "
             "Проверьте, что каждая связка грамматична с любым существительным внутри кавычек.", "",
             "| слот | что подставляется | связки после слота |", "|---|---|---|"]
    what = {"goal": "искомая величина (\"ауырлық күші\")", "d1": "данное с единицей (\"2,5 т\")",
            "d2": "второе данное", "feature": "признак варианта (\"сілті\")", "f1": "формула вещества (\"H2O\")",
            "code": "фрагмент кода (\"for i in range(5)\")", "term": "устар. = goal"}
    for k, vs in conn.items():
        lines.append(f"| `{{{k}}}` | {esc(what.get(k, ''))} | {esc('; '.join(sorted(v for v in vs if v)) or '—')} |")
    lines += ["", f"## 2. Уникальные тексты ({len(groups)})", "",
              "| # | текст (KZ) | смысл (RU) | где используется | замечание |", "|---|---|---|---|---|"]
    for i, (kz, g) in enumerate(groups.items(), 1):
        ids = g["ids"]
        where = ", ".join(f"`{x}`" for x in ids[:4]) + (f" и ещё {len(ids) - 4}" if len(ids) > 4 else "")
        lines.append(f"| {i} | {esc(kz)} | {esc(g['ru'])} | {where} | |")
    lines += ["", "## 3. Системный промпт (KZ)", "", "```", prompt.SYSTEM[KZ], "```", "",
              "### Он же по-русски", "", "```", prompt.SYSTEM[RU], "```"]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{sum(len(g['ids']) for g in groups.values())} мест, {len(groups)} уникальных → {out}")


if __name__ == "__main__":
    main()
