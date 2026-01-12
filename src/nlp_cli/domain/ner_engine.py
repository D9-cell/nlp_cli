from typing import Protocol, List

from .models import EntityResult


class NEREngine(Protocol):
    def extract(self, text: str, labels: List[str]) -> List[EntityResult]:
        ...