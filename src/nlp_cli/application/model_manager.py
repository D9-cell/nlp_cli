from typing import Optional, List
import threading
import logging

from ..domain.ner_engine import NEREngine
from ..domain.models import EntityResult
from ..core.exceptions import ModelError


class ModelManager:
    """Manages the active NER engine."""

    def __init__(self) -> None:
        self._engine: Optional[NEREngine] = None
        self._lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def set_engine(self, engine: NEREngine) -> None:
        """Set the active NER engine."""
        with self._lock:
            if self._engine is not None:
                self.logger.info("Unloading previous NER engine")
                # Clear GPU memory if available
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        self.logger.debug("Cleared CUDA cache")
                except ImportError:
                    pass
            self._engine = engine
            self.logger.info(f"Switched to new NER engine: {type(engine).__name__}")

    def extract(self, text: str, labels: List[str]) -> List[EntityResult]:
        """Extract entities using the active engine."""
        with self._lock:
            if self._engine is None:
                raise ModelError("No NER engine is set")
            return self._engine.extract(text, labels)