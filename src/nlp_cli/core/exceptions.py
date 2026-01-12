class BaseAppError(Exception):
    pass


class ConfigError(BaseAppError):
    pass


class ModelError(BaseAppError):
    pass