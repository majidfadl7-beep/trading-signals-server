import json
import logging
import os
import firebase_admin
from firebase_admin import credentials, messaging

logger = logging.getLogger("notifier")

_firebase_initialized = False


def init_firebase() -> None:
    global _firebase_initialized
    if _firebase_initialized:
        return

    cred_path = os.getenv("FIREBASE_CREDENTIALS_PATH", "serviceAccountKey.json")
    cred_json_env = os.getenv("FIREBASE_CREDENTIALS_JSON")

    try:
        if cred_json_env:
            cred_dict = json.loads(cred_json_env)
            cred = credentials.Certificate(cred_dict)
            firebase_admin.initialize_app(cred)
            _firebase_initialized = True
            logger.info("Firebase initialized from environment variable.")
        elif os.path.exists(cred_path):
            cred = credentials.Certificate(cred_path)
            firebase_admin.initialize_app(cred)
            _firebase_initialized = True
            logger.info("Firebase initialized from %s", cred_path)
        else:
            logger.warning("Firebase credentials not found yet. Push notifications are paused.")
    except Exception as exc:
        logger.error("Failed to initialize Firebase: %s", exc)


def send_signal_notification(signal: dict, topic: str = "all_signals") -> bool:
    init_firebase()
    if not _firebase_initialized:
        logger.info("[DRY-RUN SIGNAL] %s", signal)
        return False

    side_ar = "شراء (BUY)" if signal["side"] == "BUY" else "بيع (SELL)"
    title = f"{signal['symbol']} | {side_ar} ({signal['score']}/10)"
    body = (
        f"دخول: {signal['entry']} | وقف: {signal['sl']} | "
        f"هدف 1: {signal['tp1']} | هدف 2: {signal['tp2']}"
    )

    data_payload = {k: str(v) for k, v in signal.items()}

    message = messaging.Message(
        notification=messaging.Notification(title=title, body=body),
        data=data_payload,
        topic=topic,
        android=messaging.AndroidConfig(
            priority="high",
            notification=messaging.AndroidNotification(
                channel_id="trading_signals_channel",
                sound="default",
            ),
        ),
    )

    try:
        response = messaging.send(message)
        logger.info("Sent FCM notification: %s", response)
        return True
    except Exception as exc:
        logger.error("Error sending FCM notification: %s", exc)
        return False