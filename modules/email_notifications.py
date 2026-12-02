"""Optional background email delivery for recorded alerts."""
from email.message import EmailMessage
import logging
import os
from queue import Full, Queue
import smtplib
import ssl
import threading

logger = logging.getLogger(__name__)


class EmailNotifications:
    def __init__(self, send, capacity=100):
        self._send = send
        self._queue = Queue(maxsize=capacity)
        self._lock = threading.Lock()
        self._counts = {"queued": 0, "accepted": 0, "failed": 0, "dropped": 0}
        self._thread = threading.Thread(target=self._run, daemon=True, name="safeguard-email")
        self._thread.start()

    @classmethod
    def from_environment(cls):
        host = os.getenv("SAFEGUARD_SMTP_HOST")
        sender = os.getenv("SAFEGUARD_EMAIL_FROM")
        recipient = os.getenv("SAFEGUARD_EMAIL_TO")
        if not any((host, sender, recipient)):
            return None
        if not all((host, sender, recipient)):
            raise ValueError("Email requires SAFEGUARD_SMTP_HOST, SAFEGUARD_EMAIL_FROM and SAFEGUARD_EMAIL_TO")
        port = int(os.getenv("SAFEGUARD_SMTP_PORT", "465"))
        username = os.getenv("SAFEGUARD_SMTP_USERNAME")
        password = os.getenv("SAFEGUARD_SMTP_PASSWORD")
        if bool(username) != bool(password):
            raise ValueError("SMTP username and password must be configured together")

        def send(record):
            message = EmailMessage()
            message["From"] = sender
            message["To"] = recipient
            message["Subject"] = f"Safeguard alert: {record['alert_type']}"
            message.set_content(f"{record['message']}\nCamera: {record['camera_id']}\nTime: {record['timestamp']}\n")
            with smtplib.SMTP_SSL(host, port, timeout=5, context=ssl.create_default_context()) as smtp:
                if username:
                    smtp.login(username, password)
                smtp.send_message(message)

        return cls(send)

    def enqueue(self, record):
        with self._lock:
            try:
                self._queue.put_nowait(record.copy())
            except Full:
                self._counts["dropped"] += 1
            else:
                self._counts["queued"] += 1

    def _run(self):
        while True:
            record = self._queue.get()
            try:
                self._send(record)
            except Exception:
                logger.warning("Email notification failed for %s", record["alert_type"])
                outcome = "failed"
            else:
                outcome = "accepted"
            finally:
                with self._lock:
                    self._counts["queued"] -= 1
                    self._counts[outcome] += 1
                self._queue.task_done()

    def status(self):
        with self._lock:
            return {"enabled": True, **self._counts}
