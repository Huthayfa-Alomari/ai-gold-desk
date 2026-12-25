# Safety and Security Model

## Non-negotiable defaults

| Setting | Default | Meaning |
|---|---|---|
| mode | signal_only | analysis only; no orders at all |
| dry_run | true | even approved trades are simulated |
| kill_switch | true | hard execution block |
| autonomous_enabled | false | autonomous mode needs explicit opt-in |
| demo_only | true | execution re-verifies the account is a demo account |

Changing any of these is a manual, local, audited decision — never via a commit
or remote command.

## Execution gating chain

1. Calendar gate (fresh events.txt with future events, event windows).
2. Live-quote and data-integrity gates (all eight timeframes).
3. Committee typed contract (Red Team veto cannot be overridden).
4. RiskManager re-validation (spread, RR, ATR bounds, daily baseline loss,
   drawdown, open positions, daily trade cap).
5. Mode dispatch (signal_only never orders; semi_auto needs a fresh Telegram
   approval; autonomous requires explicit flags AND demo account).
6. `order_send` exists only in `execution.py`; every path to it is
   regression-tested.

## Approval security

Approvals are bound to the SHA-256 hash of the canonical serialized plan,
carry a 128-bit one-time token, expire, and are consumed inside a SQLite
immediate transaction (concurrent consumers race to a single winner). Hash
or token mismatch is audited and fails closed.

Telegram callback authorization is layered and fail-closed: chat id, user id
(explicit allow-list or private-chat owner fallback), callback-data format,
then the store-level token/hash/expiry/single-use checks, then execution-time
revalidation. Rejected or invalid callbacks emit audit events
(`telegram_callback_rejected` / `telegram_callback_invalid`) that contain
identity fields only — never tokens.

## Account-scoped risk state

The daily equity baseline and the equity high-water mark are keyed by a
validated account identity (broker server + login + currency + trade mode;
no secrets). Switching accounts on a shared database can never import another
account's baseline or peak. Legacy rows without identifiable ownership are
preserved on disk but never trusted: a fresh account-scoped baseline is
established on first use, and the deal-based conservative loss signal still
covers the same broker day.

## Secret handling

- Secrets live only in the local `.env` (git-ignored).
- The LLM router reads keys from environment variables and never logs them.
- The dashboard renders status only; it has no credentials and cannot execute.

## Never do

- Don't commit `.env`, tokens, keys, or a populated `events.txt` with private data.
- Don't enable autonomous or live trading based on passing tests alone:
  prolonged demo forward-testing and audit review come first.
