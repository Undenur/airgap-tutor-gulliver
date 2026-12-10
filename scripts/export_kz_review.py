"""Выгрузка всех казахских текстов (шаблоны, запасные ответы, системный промпт, подписи)
в docs/kz_review.md: таблица id | текст KZ | смысл по-русски — для вычитки носителем.
Русский смысл берётся из параллельной позиции ru.yaml / RU-версии того же объекта."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config as C, fallbacks, prompt, quality, templates  # noqa: E402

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
    for key, kv in prompt.LABELS[KZ].items():
        yield f"prompt.label.{key}", kv, prompt.LABELS[RU][key]
    for i, (a, b) in enumerate(zip(quality.BLACKLIST_EXTRA[KZ], quality.BLACKLIST_EXTRA[RU])):
        yield f"blacklist.{i + 1}", a, b


def main():
    out = os.path.join(C.ROOT, "docs", "kz_review.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lines = ["# Казахские тексты на вычитку носителем", "",
             "Сгенерировано `scripts/export_kz_review.py` — не править вручную, правки вносить в "
             "`src/templates/kz.yaml`, `src/fallbacks.py`, `src/prompt.py`.",
             "`{term}` — подставляемый термин из условия (в кавычках, им. падеж). Цифр в шаблонах быть не должно.",
             "", "Отметьте ошибочные строки в колонке «замечание».", "",
             "| id | текст (KZ) | смысл (RU) | замечание |", "|---|---|---|---|"]
    n = 0
    for rid, kz, ru in rows():
        lines.append(f"| `{rid}` | {esc(kz)} | {esc(ru)} | |")
        n += 1
    lines += ["", "## Системный промпт (KZ)", "", "```", prompt.SYSTEM[KZ], "```", "",
              "### Он же по-русски (смысловой эквивалент — RU-версия промпта)", "", "```", prompt.SYSTEM[RU], "```"]
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{n} строк → {out}")


if __name__ == "__main__":
    main()
