# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `MetaTrader5 is unavailable` | no MT5 terminal / not Windows | run on Windows with the terminal open |
| `MT5 initialize failed` | terminal not running or logged out | open MT5, log in, rerun |
| `Symbol XAUUSD is unavailable in Market Watch` | symbol not added | add it in Market Watch |
| `Symbol specification field 'point' must be positive` | broken broker spec | pick another broker/symbol instance |
| `Duplicate/missing/unsynchronized candles` | feed gap or terminal cache issue | restart the terminal; investigate the feed |
| `data is stale ... while the market is open` | terminal stopped updating | reconnect the terminal |
| `NO TRADE: events.txt is missing/stale` | calendar not maintained | refresh events.txt with future UTC events |
| `NO TRADE: macro/news analyst unavailable` | LLM provider keys/model down | check `.env` or the Ollama service |
| `no provider could serve tier` | Ollama not running / wrong model names | start Ollama, verify /v1/models, fix .env |
| `Approval ... منتهي` | approval expired (default 90 s) | approve faster or raise `approval_ttl_seconds` (max 900) |
| `Price moved too far since approval` | market moved beyond drift budget | expected protection; wait for the next signal |
| `Daily loss limit reached` | baseline-based stop | stop for the broker day; review audit trail |
| Telegram buttons dead | bot on wrong machine / chat mismatch | run the desk and bot on the same machine; verify chat id |
| slow meetings on Ollama | local model latency | smaller quick model, or switch provider |

Always inspect `gold_desk.db` → `audit` (or `Store.recent_events`) — every
gate records why it blocked.
