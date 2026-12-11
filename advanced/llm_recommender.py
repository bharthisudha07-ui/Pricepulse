"""LLM-based personalised pricing recommendations (e.g. SAP Generative AI Hub).

The LLM only sees aggregated, non-personal context (segment, not individual).
Its suggestion is advisory: it is parsed and clipped to the guard-rails.

NOTE: `call_sap_genai_hub` is a placeholder - adapt URL/payload/auth to your own
SAP Generative AI Hub deployment. Inject any `call_fn(prompt)->str` for testing.
"""
import json
import os
import re

import requests

from src.config import MIN_MULTIPLIER, MAX_MULTIPLIER


def build_prompt(ctx: dict) -> str:
    return (
        "You are a pricing analyst. Given the context, suggest a price multiplier "
        f"between {MIN_MULTIPLIER} and {MAX_MULTIPLIER} relative to the base price.\n"
        f"Context: {json.dumps(ctx)}\n"
        'Reply ONLY with JSON: {"multiplier": <float>, "reason": "<one sentence>"}'
    )


def call_sap_genai_hub(prompt: str) -> str:
    url, token = os.environ["SAP_GENAI_URL"], os.environ["SAP_GENAI_TOKEN"]
    r = requests.post(url, headers={"Authorization": f"Bearer {token}"},
                      json={"messages": [{"role": "user", "content": prompt}]}, timeout=10)
    r.raise_for_status()
    return json.dumps(r.json())          # adapt to the response schema of your deployment


def recommend_with_llm(ctx: dict, call_fn=call_sap_genai_hub) -> dict:
    text = call_fn(build_prompt(ctx))
    m = re.search(r'"multiplier"\s*:\s*([0-9.]+)', text)
    mult = float(m.group(1)) if m else 1.0
    mult = min(max(mult, MIN_MULTIPLIER), MAX_MULTIPLIER)
    reason = re.search(r'"reason"\s*:\s*"([^"]*)"', text)
    return {"multiplier": round(mult, 3),
            "suggested_price": round(ctx["base_price"] * mult, 2),
            "reason": reason.group(1) if reason else ""}
