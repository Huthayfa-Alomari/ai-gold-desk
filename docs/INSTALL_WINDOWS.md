# Windows Installation

Target machine: Windows 10/11, 64-bit. The system runs on demo accounts only.

## 1. Python 3.11 (64-bit)

Install from python.org. In PowerShell verify:

    py -3.11 --version

## 2. MetaTrader 5

1. Install MT5 from your broker.
2. Open a DEMO account (the execution layer blocks live accounts by code).
3. Log in, keep the terminal running, make sure `XAUUSD` appears in Market Watch.

## 3. Project setup

    git clone <your-fork>
    cd ai-gold-desk
    git checkout feat/three-operating-modes
    py -3.11 -m venv .venv
    .venv\Scripts\activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## 4. Local secrets and calendar

    copy .env.example .env
    copy events.example.txt events.txt

- Put `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` and the LLM keys in `.env` (never commit it).
- Fill `events.txt` with high-impact events in UTC (`YYYY-MM-DD HH:MM Event name`), at least one future event, refreshed at least every 48 hours. When the file is missing, stale or has no future events, the system stops trading.

## 5. Verify offline

    python -m pytest -q

All tests run offline: no broker, no Telegram, no LLM keys, no flaky time assertions.

## 6. Choose the model backend

- Default: TradingAgents credentials in `.env`.
- Local and free: set `LLM_PROVIDER=ollama` and follow [OLLAMA_SETUP.md](OLLAMA_SETUP.md).

## 7. First run (signal-only)

    python main.py

Defaults are analysis-only. A `dashboard.html` file is refreshed every cycle; open it in any browser. Signals appear on Telegram when configured; no order is ever sent in signal_only mode regardless of any approval.
