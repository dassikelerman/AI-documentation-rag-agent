"""הבדיקות רצות בלי רשת: המודל ו-Pinecone מדומים."""
import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["COHERE_API_KEY"] = "offline"
os.environ["PINECONE_API_KEY"] = "offline"

from llama_index.core import Settings
from llama_index.core.llms import ChatMessage, ChatResponse, LLMMetadata
from llama_index.core.llms.mock import MockLLM

from rag_agent import llm
from rag_agent.retrieval import retriever


class FakeLLM(MockLLM):
    """מחזיר תשובות מוכנות מראש לפי הסדר, ושומר מה נשלח אליו."""

    calls: list = []
    replies: list = []

    @property
    def metadata(self):
        return LLMMetadata(is_chat_model=True)

    async def achat(self, messages, **kwargs):
        self.calls.append(messages)
        reply = self.replies.pop(0) if self.replies else RuntimeError("down")
        if isinstance(reply, Exception):
            raise reply
        return ChatResponse(message=ChatMessage(role="assistant", content=reply))


@pytest.fixture(autouse=True)
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(Settings, "_llm", fake)

    def no_vectors(*_):
        raise RuntimeError("offline")

    monkeypatch.setattr(retriever, "search_vectors", no_vectors)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(llm.asyncio, "sleep", lambda s: real_sleep(0))
    return fake
