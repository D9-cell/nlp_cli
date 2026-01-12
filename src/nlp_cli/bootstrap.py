import warnings

from .core.config import Config
from .core.logging import setup_logging
from .application.model_manager import ModelManager
from .application.ner_service import NERService
from .infrastructure.huggingface.gliner import GLiNEREngine
from .infrastructure.huggingface.bert import BERTNEREngine
from .core.exceptions import ConfigError


def suppress_third_party_warnings() -> None:
    """Suppress known noisy third-party warnings without affecting application warnings."""
    # Suppress FutureWarning from huggingface_hub about deprecated resume_download
    warnings.filterwarnings("ignore", category=FutureWarning, module="huggingface_hub")
    # Suppress UserWarning about sentencepiece tokenizer byte fallback
    warnings.filterwarnings("ignore", message=".*sentencepiece.*", category=UserWarning)
    # Suppress UserWarning about TypedStorage deprecation
    warnings.filterwarnings("ignore", message=".*TypedStorage.*", category=UserWarning)


def create_app() -> NERService:
    """Create and wire the application."""
    suppress_third_party_warnings()
    config = Config()
    setup_logging(config.log_level)
    model_manager = ModelManager()
    if config.model_name == "gliner":
        engine = GLiNEREngine()
    elif config.model_name == "bert":
        engine = BERTNEREngine()
    else:
        raise ConfigError(f"Unsupported model: {config.model_name}")
    model_manager.set_engine(engine)
    service = NERService(model_manager)
    return service
    model_manager = ModelManager()
    if config.model_name == "gliner":
        engine = GLiNEREngine()
    elif config.model_name == "bert":
        engine = BERTNEREngine()
    else:
        raise ConfigError(f"Unsupported model: {config.model_name}")
    model_manager.set_engine(engine)
    service = NERService(model_manager)
    return service


def switch_model(service: NERService, model_name: str) -> None:
    """Switch the active model at runtime."""
    if model_name == "gliner":
        engine = GLiNEREngine()
        service._model_manager.set_engine(engine)
    elif model_name == "bert":
        engine = BERTNEREngine()
        service._model_manager.set_engine(engine)
    else:
        raise ConfigError(f"Unsupported model: {model_name}")