# Local Ollama Setup (optional, free, private)

The system can run its LLM calls entirely on your machine through Ollama's
OpenAI-compatible API. This project never downloads, installs or starts
Ollama — you do that yourself.

## 1. Install Ollama for Windows

Download from https://ollama.com/download/windows and follow the installer.
The service runs at `http://localhost:11434` by default.

## 2. Pull the models you want (example sizes)

    ollama pull qwen2.5:7b-instruct      # quick tier
    ollama pull qwen2.5:14b-instruct     # deep tier

Any chat-capable model works; adjust the names in `.env`. Structured output
is parsed from the model's JSON reply, so instruction-following models give
the best results.

## 3. Enable in .env

    LLM_PROVIDER=ollama
    OLLAMA_BASE_URL=http://localhost:11434/v1
    OLLAMA_QUICK_MODEL=qwen2.5:7b-instruct
    OLLAMA_DEEP_MODEL=qwen2.5:14b-instruct

## 4. Verify

    curl http://localhost:11434/v1/models

The `ollama` mode uses this local endpoint only. It retries transient failures
but never sends committee prompts to a hosted fallback; if Ollama is unavailable,
the cycle fails closed. The optional `OPENAI_COMPAT_*` settings are used only
when you explicitly select `LLM_PROVIDER=router`.

## Notes

- Committee meetings make ~18 quick calls + 2 deep calls; local models take
  minutes per meeting on small GPUs/CPUs. Patience or a smaller quick model
  is advised.
- In `ollama` mode, if Ollama is not running, meetings fail closed: no signal is issued.
- Do not set `LLM_PROVIDER=router` unless you explicitly want the configured compatible endpoint as a fallback.
