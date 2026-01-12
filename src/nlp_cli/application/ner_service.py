from typing import List

from .model_manager import ModelManager
from ..domain.models import EntityResult


class NERService:
    """Service for named entity recognition."""

    def __init__(self, model_manager: ModelManager) -> None:
        self._model_manager = model_manager

    def extract_entities(self, text: str, labels: List[str]) -> List[EntityResult]:
        """Extract entities from text."""
        return self._model_manager.extract(text, labels)