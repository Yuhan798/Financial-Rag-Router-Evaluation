"""Parse and validate raw LLM outputs."""

import json
from typing import Dict, Optional, Tuple

from pydantic import ValidationError

from .schemas import RouterOutput


def extract_json(text: str) -> Dict:
    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1:
        raise json.JSONDecodeError("No JSON object found", text, 0)

    return json.loads(text[start:end + 1])


def validate_output(raw_text: str) -> Tuple[Optional[RouterOutput], Optional[str]]:
    try:
        data = extract_json(raw_text)
        parsed = RouterOutput(**data)
        return parsed, None
    except json.JSONDecodeError as e:
        return None, f"JSON解析失败: {e}"
    except ValidationError as e:
        return None, f"Schema校验失败: {e}"
