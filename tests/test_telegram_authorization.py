"""Telegram callback authorization: identity gating, invalid-data rejection
and fail-closed audit events. All offline; no network calls are attempted.

Store-level approval security (token, hash, expiry, single use, legacy
migration, tampering) is covered by tests/test_store_approval.py.
"""
import json

from telegram_bot import TelegramBot


class RecordingAudit:
    def __init__(self):
        self.events = []

    def append_event(self, name, payload):
        self.events.append((name, payload))


class Bot:
    """TelegramBot with the network layer stubbed out."""

    def __init__(self, chat_id="100", allowed_user_id=""):
        self.audit = RecordingAudit()
        self.bot = TelegramBot(token="test-token", chat_id=chat_id,
                               allowed_user_id=allowed_user_id,
                               audit=self.audit.append_event)
        self.answers = []
        self.bot._answer = lambda callback_id, text: self.answers.append((callback_id, text))
        self.handled = []

    def handler(self, action, approval_id, actor, token):
        self.handled.append((action, approval_id, actor, token))

    def process(self, callback, update_id=1):
        self.bot._process_update({"update_id": update_id, "callback_query": callback},
                                 self.handler)


def callback_query(chat_id=100, actor_id=100, data="approve|abc123|" + "a" * 32):
    return {"id": "cb-1", "from": {"id": actor_id},
            "message": {"chat": {"id": chat_id}}, "data": data}


def test_authorized_callback_reaches_handler():
    bot = Bot()
    bot.process(callback_query())
    assert bot.handled == [("approve", "abc123", "100", "a" * 32)]
    assert bot.answers[-1][1] == "Request received"
    assert bot.audit.events == []


def test_unauthorized_user_is_rejected_and_audited():
    bot = Bot()
    bot.process(callback_query(actor_id=999))
    assert bot.handled == []
    assert bot.answers[0][1] == "Not authorized"
    assert bot.audit.events[0][0] == "telegram_callback_rejected"
    assert bot.audit.events[0][1]["reason"] == "wrong_user"


def test_unauthorized_chat_is_rejected_and_audited():
    bot = Bot(chat_id="100")
    bot.process(callback_query(chat_id=200, actor_id=200))
    assert bot.handled == []
    assert bot.audit.events[0][0] == "telegram_callback_rejected"
    assert bot.audit.events[0][1]["reason"] == "wrong_chat"


def test_missing_identity_fields_fail_closed():
    bot = Bot()
    bot.process({"id": "cb-2", "data": "approve|abc123|" + "a" * 32})  # no from/message
    assert bot.handled == []
    assert bot.answers[0][1] == "Not authorized"
    assert bot.audit.events[0][1]["reason"] == "missing_identity"


def test_explicit_allowed_user_id_is_enforced():
    bot = Bot(chat_id="100", allowed_user_id="555")
    bot.process(callback_query(actor_id=555))       # allowed operator user
    assert len(bot.handled) == 1
    bot.process(callback_query(actor_id=100))       # chat owner without allow-list
    assert len(bot.handled) == 1                    # second callback rejected
    assert bot.audit.events[-1][1]["reason"] == "wrong_user"


def test_invalid_callback_data_is_rejected_and_audited():
    bot = Bot()
    for data in ("inject|abc|b" * 2, f"approve|abc123|{'z' * 32}", "approve|abc123|short",
                 "approve|abc123", "nonsense"):
        bot.process(callback_query(data=data))
    assert bot.handled == []
    assert all(event[0] == "telegram_callback_invalid" for event in bot.audit.events)
    assert bot.answers[-1][1] == "Invalid or expired request"


def test_audit_events_never_contain_the_callback_token():
    bot = Bot()
    token = "deadbeef" * 4
    bot.process(callback_query(actor_id=999, data=f"approve|abc123|{token}"))
    bot.process(callback_query(data=f"approve|abc123|{token[:-1]}x"))
    blob = json.dumps(bot.audit.events)
    assert token not in blob
    assert token[:-1] not in blob


def test_handler_exception_does_not_crash_the_loop():
    bot = Bot()

    def failing_handler(*args):
        raise RuntimeError("approval execution blocked")

    bot.bot._process_update({"update_id": 1, "callback_query": callback_query()},
                            failing_handler)
    assert bot.answers[-1][1] == "Invalid or expired request"
