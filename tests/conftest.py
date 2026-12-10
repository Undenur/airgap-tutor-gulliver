import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402


@pytest.fixture
def model_path(monkeypatch):
    """Тесты механики пути модели (зазор промпта, бюджет, регенерация, фильтры) на RU-записях без
    установленного типа ошибки: в бою там модель не зовут (C.MODEL_DIAG_ESTABLISHED_ONLY), здесь — включаем."""
    from src import config as C
    monkeypatch.setattr(C, "MODEL_DIAG_ESTABLISHED_ONLY", ())
