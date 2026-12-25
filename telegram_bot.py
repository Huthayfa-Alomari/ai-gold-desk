"""Telegram Bot API: signal delivery and authenticated inline approval callbacks.

Callback authorization is fail-closed and layered:
1. Chat id and user id must match the configured operator identity
   (TelegramBot._classify_callback; unauthorized callbacks are audited).
2. Callback data must parse into action|approval_id|token with a 32-hex token.
3. The store consumes the approval: correct approval id + opaque token +
   SHA-256 payload hash + not expired + single use, inside a SQLite immediate
   transaction (store.decide_approval). Wrong token/payload never consumes.
4. Execution re-validates the plan against live risk limits before any order.

Audit events never contain callback tokens or plan payloads.
"""
from __future__ import annotations
import os
import threading
import requests


CALLBACK_TOKEN_CHARS = "0123456789abcdef"


class TelegramBot:
    def __init__(self, token=None, chat_id=None, allowed_user_id=None, audit=None):
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = str(chat_id or os.getenv("TELEGRAM_CHAT_ID", ""))
        self.allowed_user_id = str(
            allowed_user_id if allowed_user_id is not None
            else os.getenv("TELEGRAM_ALLOWED_USER_ID", ""))
        self.offset = 0
        self.stop_event = threading.Event()
        self.session = requests.Session()
        # Optional audit sink: callable(event_name, payload_dict). Auditing
        # must never crash the polling loop and never receives tokens.
        self.audit = audit

    def _audit(self, event, payload):
        if self.audit is None:
            return
        try:
            self.audit(event, payload)
        except Exception:
            pass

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

    def _classify_callback(self, callback):
        """Pure authorization decision for one callback query.

        Returns (authorized, reason, chat_id, actor_id). Only identity fields
        are inspected here; approval id, token, hash, expiry and single-use
        are enforced by the store when the decision is consumed.
        """
        message = callback.get("message") or {}
        chat_id = str((message.get("chat") or {}).get("id", ""))
        actor_id = str((callback.get("from") or {}).get("id", ""))
        if not chat_id or not actor_id:
            return False, "missing_identity", chat_id, actor_id
        if chat_id != self.chat_id:
            return False, "wrong_chat", chat_id, actor_id
        # Owner fallback: without an explicit allow-list, the actor must be
        # the private chat owner (user id == chat id).
        expected_user = self.allowed_user_id or self.chat_id
        if actor_id != expected_user:
            return False, "wrong_user", chat_id, actor_id
        return True, "", chat_id, actor_id

    @staticmethod
    def _parse_callback_data(data):
        """action|approval_id|token with a 32-hex token, or None (invalid)."""
        try:
            action, approval_id, approval_token = str(data).split("|", 2)
        except ValueError:
            return None
        if (
            action not in {"approve", "reject"}
            or len(approval_id) > 32
            or len(approval_token) != 32
            or any(ch not in CALLBACK_TOKEN_CHARS for ch in approval_token)
        ):
            return None
        return action, approval_id, approval_token

    def _process_update(self, update, handler):
        """Handle one Telegram update synchronously (testable without polling)."""
        callback = update.get("callback_query") or {}
        callback_id = str(callback.get("id", ""))
        authorized, reason, chat_id, actor_id = self._classify_callback(callback)
        if not authorized:
            self._audit("telegram_callback_rejected",
                        {"reason": reason, "chat_id": chat_id, "actor_id": actor_id})
            self._answer(callback_id, "Not authorized")
            return
        parsed = self._parse_callback_data(callback.get("data", ""))
        if parsed is None:
            self._audit("telegram_callback_invalid",
                        {"chat_id": chat_id, "actor_id": actor_id})
            self._answer(callback_id, "Invalid or expired request")
            return
        action, approval_id, approval_token = parsed
        self._answer(callback_id, "Request received")
        try:
            handler(action, approval_id, actor_id, approval_token)
        except Exception:
            self._answer(callback_id, "Invalid or expired request")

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
                    self._process_update(update, handler)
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
