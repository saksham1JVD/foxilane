"""Exception types used across qwen4-harness."""


class HarnessError(Exception):
    """Base class for user-facing harness errors."""


class ConfigError(HarnessError):
    pass


class BackendError(HarnessError):
    pass


class ClientError(HarnessError):
    """Error talking to the llama.cpp server."""


class ContextLengthError(ClientError):
    """The prompt does not fit in the server's context window."""


class ToolError(HarnessError):
    """A tool could not complete its work."""


class SessionError(HarnessError):
    pass
