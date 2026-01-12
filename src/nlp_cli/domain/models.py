from dataclasses import dataclass


@dataclass(frozen=True)
class EntityResult:
    text: str
    label: str
    start: int
    end: int
    score: float