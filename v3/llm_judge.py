"""
llm_judge.py

Shared configuration for the LLM judge used by the evaluation scripts
(evaluate_tool_calls.py, evaluate_pass_rate.py, analyze_tool_latency.py).

Defaults to OpenAI gpt-4o, as in the published results. Any OpenAI-compatible
endpoint can be used instead:

    # DeepSeek (shortcut)
    JUDGE_PROVIDER=deepseek DEEPSEEK_API_KEY=sk-... python evaluate_pass_rate.py --use-llm ...

    # Any OpenAI-compatible server (vLLM, etc.)
    JUDGE_BASE_URL=http://localhost:8000/v1 JUDGE_API_KEY=EMPTY JUDGE_MODEL=<served model> python ...

Environment variables:
    JUDGE_PROVIDER   "openai" (default) or "deepseek"; sets defaults for the three below
    JUDGE_MODEL      model name (openai: gpt-4o, deepseek: deepseek-chat)
    JUDGE_BASE_URL   API base URL (openai: OPENAI_BASE_URL or the OpenAI default; deepseek: https://api.deepseek.com)
    JUDGE_API_KEY    API key (openai: OPENAI_API_KEY; deepseek: DEEPSEEK_API_KEY)

Scores from a judge other than gpt-4o are not directly comparable with published results.
"""

import os

# Judge keys may live in v3/.env or v3/.env.local (both gitignored); values
# already set in the environment take precedence.
try:
    from dotenv import load_dotenv

    _here = os.path.dirname(os.path.abspath(__file__))
    for _name in (".env.local", ".env"):
        load_dotenv(os.path.join(_here, _name), override=False)
except ImportError:
    pass

_PROVIDERS = {
    "openai": {"model": "gpt-4o", "base_url": None, "key_env": "OPENAI_API_KEY"},
    "deepseek": {"model": "deepseek-chat", "base_url": "https://api.deepseek.com", "key_env": "DEEPSEEK_API_KEY"},
}


def _provider() -> dict:
    name = (os.getenv("JUDGE_PROVIDER") or "openai").lower()
    if name not in _PROVIDERS:
        raise ValueError(f"Unknown JUDGE_PROVIDER {name!r}; expected one of {sorted(_PROVIDERS)}")
    return _PROVIDERS[name]


JUDGE_MODEL = os.getenv("JUDGE_MODEL") or _provider()["model"]


def judge_client_kwargs() -> dict:
    """Keyword arguments for openai.OpenAI(...)."""
    p = _provider()
    kwargs = {}
    base_url = os.getenv("JUDGE_BASE_URL") or p["base_url"]
    if base_url:
        kwargs["base_url"] = base_url
    api_key = os.getenv("JUDGE_API_KEY") or os.getenv(p["key_env"])
    if api_key:
        kwargs["api_key"] = api_key
    return kwargs


def make_judge_client():
    """Create the OpenAI-compatible client for the judge."""
    from openai import OpenAI

    return OpenAI(**judge_client_kwargs())


def describe_judge() -> str:
    base = judge_client_kwargs().get("base_url") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    return f"{JUDGE_MODEL} @ {base}"
