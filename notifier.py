import logging

logger = logging.getLogger("notifier")


def init_firebase() -> None:
    logger.info("Running without Firebase; signals are served directly via /signals.")


def send_signal_notification(signal: dict, topic: str = "all_signals") -> bool:
    logger.info("[SIGNAL] %s", signal)
    return True
