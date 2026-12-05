"""
Logging utilities — standard app loggers + Agno custom logging setup.

Agno uses named logger convention:
  "agno"      → picked up automatically for Agent logs
  "agno-team" → picked up automatically for Team logs

Call setup_agno_logging() once at app startup before any agents are created.
"""

import logging
import os
import sys


def _make_handler(level: int) -> logging.StreamHandler:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    return handler


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.addHandler(_make_handler(level))
    logger.propagate = False
    return logger


def setup_agno_logging() -> None:
    """
    Wire Agno's internal agent and team loggers to our formatter.
    Call once at app startup — before any Agent or Team is instantiated.
    Debug level is controlled by the AGNO_DEBUG env var.
    """
    from agno.utils.log import configure_agno_logging

    debug = os.getenv("AGNO_DEBUG", "false").lower() == "true"
    level = logging.DEBUG if debug else logging.INFO

    agent_logger = logging.getLogger("agno")
    agent_logger.setLevel(level)
    agent_logger.addHandler(_make_handler(level))
    agent_logger.propagate = False

    team_logger = logging.getLogger("agno-team")
    team_logger.setLevel(level)
    team_logger.addHandler(_make_handler(level))
    team_logger.propagate = False

    configure_agno_logging(
        custom_agent_logger=agent_logger,
        custom_team_logger=team_logger,
    )


def is_debug_mode() -> bool:
    return os.getenv("AGNO_DEBUG", "false").lower() == "true"
