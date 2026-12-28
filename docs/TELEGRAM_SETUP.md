# Telegram Setup

1. Create a bot with @BotFather → `/newbot`, copy the token.
2. Send the bot a Start message.
3. Get your chat id: any `getUpdates`-based bot tool, or read
   https://api.telegram.org/bot<TOKEN>/getUpdates after messaging your bot.
4. Put both in `.env`:
   - `TELEGRAM_BOT_TOKEN`
   - `TELEGRAM_CHAT_ID`
   - `TELEGRAM_ALLOWED_USER_ID` (recommended: restricts approve buttons to you)
5. Run the system. In `semi_auto` mode signals come with Approve/Reject
   buttons; the callback carries an opaque one-time token, the approval
   expires after `approval_ttl_seconds`, and price/risk are revalidated
   before anything executes.

Approval security properties (all tested):
- single use: a second decision on the same id is rejected;
- expiry: expired approvals can never be consumed;
- payload hash: a tampered stored payload fails closed;
- token: 32 hex chars (128 bits), constant-time comparison;
- authorization: only the allowed user inside the configured chat;
- audit: every approval lifecycle event is recorded.

The bot must run on the same machine as the desk (polling loop).
