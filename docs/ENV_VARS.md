# Environment Variables Reference

| Variable | Used by | Default | Notes |
|---|---|---|---|
| TELEGRAM_BOT_TOKEN | telegram_bot | — | from @BotFather; local only |
| TELEGRAM_CHAT_ID | telegram_bot | — | your chat id |
| TELEGRAM_ALLOWED_USER_ID | telegram_bot | — | restricts approve buttons |
| LLM_PROVIDER | main.llm_clients | tradingagents | `ollama` for local models |
| OLLAMA_BASE_URL | llm_router | http://localhost:11434/v1 | OpenAI-compatible API |
| OLLAMA_QUICK_MODEL | llm_router | qwen2.5:7b-instruct | quick tier model |
| OLLAMA_DEEP_MODEL | llm_router | qwen2.5:14b-instruct | deep tier model |
| OPENAI_COMPAT_BASE_URL | llm_router | — | optional fallback endpoint |
| OPENAI_COMPAT_API_KEY | llm_router | — | secret; never committed |
| OPENAI_COMPAT_QUICK_MODEL | llm_router | gpt-4o-mini | |
| OPENAI_COMPAT_DEEP_MODEL | llm_router | gpt-4o | |
| DASHBOARD_PATH | main | dashboard.html | read-only status page |

TradingAgents' own required variables (for the default provider) are listed
in its documentation and belong in the same `.env`.
