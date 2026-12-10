"""Реестр детекторов Файрвола. Новый детектор = класс с name/find → добавить сюда."""
from .choice import ChoiceDetector, ChoiceExclusionDetector
from .expr import ExprDetector
from .misc import ChemDetector, QuestionDetector, RawDetector, TextDetector, YesNoDetector
from .numeric import NumericDetector
from .words import WordsDetector

DETECTORS = [NumericDetector(), ExprDetector(), WordsDetector(), ChoiceDetector(), YesNoDetector(),
             ChemDetector(), TextDetector(), RawDetector(), QuestionDetector()]
GLOBAL_DETECTORS = [ChoiceExclusionDetector()]
