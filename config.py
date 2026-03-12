from __future__ import annotations

import os
from dotenv import load_dotenv

from llama_index.core import Settings
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere

_initialized = False


def _require(name: str) -> str:
    val = (os.getenv(name) or "").strip()
    if not val:
        raise RuntimeError(f"Missing {name}. Please set it in .env")
    return val


def get_embed_model_name() -> str:
    # חשוב: אותו מודל בדיוק גם לאינדוקס וגם לשאילתות
    return (os.getenv("COHERE_EMBED_MODEL") or "embed-multilingual-v3.0").strip()


def get_llm_model_name() -> str:
    return (os.getenv("COHERE_LLM_MODEL") or "command-r-08-2024").strip()


def init_llamaindex_settings() -> None:
    global _initialized
    if _initialized:
        return

    load_dotenv()

    cohere_key = _require("COHERE_API_KEY")
    embed_model = get_embed_model_name()
    llm_model = get_llm_model_name()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    Settings.embed_model = CohereEmbedding(
        api_key=cohere_key,
        model_name=embed_model,
    )

    Settings.llm = Cohere(
        api_key=cohere_key,
        model=llm_model,
        temperature=temperature,
    )

    _initialized = True