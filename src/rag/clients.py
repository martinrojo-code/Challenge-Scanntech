"""Clientes de servicios externos, creados en un único lugar."""

from __future__ import annotations

from functools import lru_cache

from openai import AsyncOpenAI, OpenAI

from rag.config import Settings


@lru_cache(maxsize=4)
def _openai(api_key: str, timeout_s: float) -> OpenAI:
    return OpenAI(api_key=api_key, timeout=timeout_s, max_retries=3)


def openai_client(s: Settings) -> OpenAI:
    return _openai(s.require_openai_key(), s.openai_timeout_s)


def async_openai_client(s: Settings) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=s.require_openai_key(), timeout=s.openai_timeout_s, max_retries=3)


def bedrock_agent_runtime(s: Settings):
    import boto3
    from botocore.config import Config

    return boto3.client("bedrock-agent-runtime", region_name=s.aws_region,
                        config=Config(retries={"max_attempts": 5, "mode": "adaptive"}))
