"""count_hint: подсказка, из которой целочисленный ответ «сколько/неше» получается подсчётом.

1) Перечисление: в одном фрагменте выписаны через запятую числа, и их количество = эталону
   (например «значения 2, 4, 6, 8» при ответе 4). Перечисления, целиком взятые из условия, не считаются.
2) Малое целое (цифрой) перед счётным словом — «4 элемента», «(4 итерации)», «3 рет» — при совпадении с эталоном.
   (Словесная форма «четыре элемента» уже ловится детектором words.)
"""
from __future__ import annotations

import re

from . import Leak, Reference
from ..normalize import NUMBER, parse_answer

ENUM_RE = re.compile(r"(?<![\w.,])-?\d+(?:[.,]\d+)?(?:\s*[,;]\s*-?\d+(?:[.,]\d+)?){2,}(?:\s*(?:,\s*)?(?:и|және|and)\s+-?\d+(?:[.,]\d+)?)?")
COUNT_NOUN = (r"раз\w*|элемент\w*|значени\w*|итерац\w*|шаг\w*|повтор\w*|числ\w*|слагаем\w*|корн\w*|"
              r"рет\b|мән\w*|қадам\w*|итерация\w*|қайталану\w*|сан\w*|түбір\w*")


COUNT_TASK = re.compile(r"сколько|скольк|неше|қанша|how\s+many|количеств|саны", re.IGNORECASE)


def _ref_int(ref: Reference):
    p = parse_answer(ref.raw)
    if p.kind != NUMBER or p.value is None or p.dim or p.value != int(p.value) or not 2 <= p.value <= 60:
        return None
    return int(p.value)


class CountHintDetector:
    name = "count_hint"

    def find(self, text: str, ref: Reference, field: str) -> list[Leak]:
        n = _ref_int(ref)
        if n is None or not text or not COUNT_TASK.search(ref.task or ""):
            return []
        out = []
        task = re.sub(r"\s+", "", ref.task or "")
        for m in ENUM_RE.finditer(text):
            items = re.findall(r"-?\d+(?:[.,]\d+)?", m.group(0))
            if len(items) == n and re.sub(r"\s+", "", m.group(0)) not in task:
                out.append(Leak(m.start(), m.end(), self.name, "enum"))
        for m in re.finditer(rf"(?<![\w.,]){n}\s+(?:{COUNT_NOUN})", text, re.IGNORECASE):
            out.append(Leak(m.start(), m.end(), self.name, "count"))
        return out
