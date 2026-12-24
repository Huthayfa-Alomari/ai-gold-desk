"""Telegram Bot API: signal delivery and authenticated inline approval callbacks."""
from __future__ import annotations
import os
import threading
import requests


class TelegramBot:
    def __init__(self, token=None, chat_id=None):
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = str(chat_id or os.getenv("TELEGRAM_CHAT_ID", ""))
        self.allowed_user_id = os.getenv("TELEGRAM_ALLOWED_USER_ID", "")
        self.offset = 0
        self.stop_event = threading.Event()
        self.session = requests.Session()

    @property
    def configured(self):
        return bool(self.token and self.chat_id)

    def _call(self, method, payload, timeout=20):
        if not self.configured:
            raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        response = self.session.post(f"https://api.telegram.org/bot{self.token}/{method}",
                                     json=payload, timeout=timeout)
        response.raise_for_status()
        result = response.json()
        if not result.get("ok"):
            raise RuntimeError(f"Telegram API rejected {method}")
        return result["result"]

    def send_text(self, text):
        self._call("sendMessage", {"chat_id": self.chat_id, "text": text[:3900]})

    def send_approval(self, text, approval_id, approval_token):
        markup = {"inline_keyboard": [[
            {"text": "✅ Approve", "callback_data": f"approve|{approval_id}|{approval_token}"},
            {"text": "❌ Reject", "callback_data": f"reject|{approval_id}|{approval_token}"},
        ]]}
        self._call("sendMessage", {"chat_id": self.chat_id, "text": text[:3900], "reply_markup": markup})

    def _answer(self, callback_id, message):
        try:
            self._call("answerCallbackQuery", {"callback_query_id": callback_id, "text": message[:180]}, timeout=10)
        except Exception:
            pass

    def poll_forever(self, handler):
        if not self.configured:
            return
        while not self.stop_event.is_set():
            try:
                updates = self._call("getUpdates", {
                    "offset": self.offset, "timeout": 20, "allowed_updates": ["callback_query"]
                }, timeout=25)
                for update in updates:
                    self.offset = max(self.offset, int(update["update_id"]) + 1)
                    callback = update.get("callback_query") or {}
                    message = callback.get("message") or {}
                    chat_id = str((message.get("chat") or {}).get("id", ""))
                    actor_id = str((callback.get("from") or {}).get("id", ""))
                    callback_id = str(callback.get("id", ""))
                    authorized_user = actor_id == self.allowed_user_id if self.allowed_user_id else actor_id == chat_id
                    if chat_id != self.chat_id or not authorized_user:
                        self._answer(callback_id, "Not authorized")
                        continue
                    try:
                        action, approval_id, approval_token = str(callback.get("data", "")).split("|", 2)
                        if (
                            action not in {"approve", "reject"}
                            or len(approval_id) > 32
                            or len(approval_token) != 32
                            or any(ch not in "0123456789abcdef" for ch in approval_token)
                        ):
                            raise ValueError("invalid callback")
                        self._answer(callback_id, "Request received")
                        handler(action, approval_id, actor_id, approval_token)
                    except Exception:
                        self._answer(callback_id, "Invalid or expired request")
            except Exception:
                self.stop_event.wait(5)

    def start(self, handler):
        if not self.configured:
            return None
        thread = threading.Thread(target=self.poll_forever, args=(handler,), name="telegram-approvals", daemon=True)
        thread.start()
        return thread

    def stop(self):
        self.stop_event.set()
