"""LLM API client wrapper."""

import os
import time
from typing import Any, Dict

from dotenv import load_dotenv
from .constants import BASE_DIR
from .prompts import SYSTEM_PROMPT, build_user_prompt

load_dotenv(BASE_DIR / ".env")


def call_llm(query: str, model_config: Dict[str, Any], query_context_date: str = "") -> Dict[str, Any]:
    api_key = os.getenv(model_config["api_key_env"])

    if not api_key:
        raise ValueError(f"未找到环境变量: {model_config['api_key_env']}")

    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url=model_config["base_url"],
    )

    model_name = model_config["model"].lower()

    request_kwargs = {
        "model": model_config["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(query, query_context_date)},
        ],
        "temperature": model_config.get("temperature", 0),
        "timeout": model_config.get("timeout", 60),
        "stream": False,
    }

    # Qwen3 requires thinking to be disabled for non-streaming calls.
    # DeepSeek and most other OpenAI-compatible models should not receive this field.
    if "qwen3" in model_name:
        request_kwargs["extra_body"] = {"enable_thinking": False}

    start = time.time()
    response = client.chat.completions.create(**request_kwargs)
    latency = time.time() - start

    return {
        "raw_text": response.choices[0].message.content,
        "latency": latency,
    }
