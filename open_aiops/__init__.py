__title__ = "open-aiops"
__version__ = "0.1.0"
__author__ = "OpenAIOps Contributors"
__license__ = "Apache-2.0"
__description__ = "Open-source control plane for resilient, observable, and governed AI agent fleets."

from open_aiops.gateway import (
    DeadlineExceeded,
    Gateway,
    GatewayDeadlineExceeded,
    GatewayResult,
)

__all__ = [
    "Gateway",
    "GatewayResult",
    "DeadlineExceeded",
    "GatewayDeadlineExceeded",
    "__title__",
    "__version__",
    "__author__",
    "__license__",
    "__description__",
]