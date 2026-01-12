import os
from dataclasses import dataclass


@dataclass
class Config:
    model_name: str = os.getenv('MODEL_NAME', 'gliner')
    log_level: str = os.getenv('LOG_LEVEL', 'INFO')