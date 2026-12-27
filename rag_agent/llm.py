"""כל מה שקשור לקריאה למודל: אתחול, ניסיונות חוזרים, מגבלת קצב ופענוח JSON."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, MessageRole
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere

from rag_agent.settings import require_env, settings
from rag_agent.text_utils import safe_str

logger = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    def __init__(self, cause: Optional[Exception]):
        super().__init__(repr(cause))
        self.rate_limited = _is_rate_limit(cause)


def _is_rate_limit(e: Optional[Exception]) -> bool:
    return "TooManyRequests" in type(e).__name__ or getattr(e, "status_code", None) == 429


def configure_llama_index(**llm_options: Any) -> None:
    """קובע את המודלים לכל LlamaIndex. נקרא פעם אחת בתחילת כל תוכנית."""
    api_key = require_env("COHERE_API_KEY")
    Settings.embed_model = CohereEmbedding(api_key=api_key, model_name=settings.embed_model)
    Settings.llm = Cohere(
        api_key=api_key, model=settings.llm_model, temperature=settings.temperature, **llm_options
    )


def chat_messages(system: str, user: str) -> List[ChatMessage]:
    return [
        ChatMessage(role=MessageRole.SYSTEM, content=system),
        ChatMessage(role=MessageRole.USER, content=user),
    ]


async def complete(messages: List[ChatMessage], *, timeout: float, attempts: int = 1) -> str:
    """מחזיר את טקסט התשובה, או זורק LLMUnavailable אחרי שכל הניסיונות נכשלו."""
    last: Optional[Exception] = None
    for attempt in range(attempts):
        try:
            resp = await asyncio.wait_for(Settings.llm.achat(messages), timeout=timeout)
            text = safe_str(resp.message.content)
            if text:
                return text
            last = RuntimeError("empty response")
        except Exception as e:
            last = e
        logger.warning("LLM call failed (attempt %d/%d): %r", attempt + 1, attempts, last)
        if attempt + 1 < attempts:
            delays = settings.rate_limit_delays
            await asyncio.sleep(
                delays[min(attempt, len(delays) - 1)] if _is_rate_limit(last) else settings.retry_delay
            )
    raise LLMUnavailable(last)


def json_text(text: str) -> str:
    """החלק של ה-JSON בתשובה, בלי ``` ובלי טקסט מסביב."""
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if 0 <= start < end else text.strip()


def parse_json(text: str) -> Dict[str, Any]:
    data = json.loads(json_text(text))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data
