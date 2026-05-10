"""Logger centralizado (Loguru) com formato compacto colorido."""
from __future__ import annotations

import logging
import sys

from loguru import logger

# Reseta handlers padrão e instala um único stderr formatado.
logger.remove()
logger.add(
    sys.stderr,
    format=(
        "<green>{time:HH:mm:ss}</green> | "
        "<level>{level:<8}</level> | "
        "<cyan>{name}</cyan> - {message}"
    ),
    level="DEBUG",
    colorize=True,
)


# Encaminha logging stdlib (usado por pyquotex/websockets) para o loguru
class _InterceptStdlibLogging(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except Exception:
            level = record.levelno
        logger.opt(depth=6, exception=record.exc_info).log(
            level, record.getMessage()
        )


logging.basicConfig(handlers=[_InterceptStdlibLogging()], level=logging.DEBUG)
# Silencia bibliotecas barulhentas mas mantém pyquotex em DEBUG
for noisy in ("httpx", "httpcore", "websockets.client", "asyncio"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logging.getLogger("pyquotex").setLevel(logging.DEBUG)

__all__ = ["logger"]
