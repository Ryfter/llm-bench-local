"""Load and unload models on an Ollama server, mirroring `lms_http`."""
from __future__ import annotations

from llm_bench_local import errors
from llm_bench_local.client import OpenAIClient


def loaded(client: OpenAIClient) -> list[str]:
    try:
        payload = client.get_json("/api/ps")
    except errors.LLMBenchError:
        return []
    return [m["name"] for m in payload.get("models") or [] if m.get("name")]


def context(client: OpenAIClient, instance_id: str) -> int | None:
    """The context a loaded model really has; None if the server does not say."""
    try:
        payload = client.get_json("/api/ps")
    except errors.LLMBenchError:
        return None
    names = (instance_id, f"{instance_id}:latest")
    return next((m.get("context_length") for m in payload.get("models") or []
                 if m.get("name") in names), None)


def load(client: OpenAIClient, model: str, *, context: int) -> str | None:
    """Ollama takes its context from the model or server settings, not from here."""
    try:
        client.post_json("/api/generate", {"model": model, "stream": False, "keep_alive": "30m"})
    except errors.LLMBenchError:
        return None
    return model


def unload(client: OpenAIClient, instance_id: str) -> bool:
    try:
        client.post_json("/api/generate",
                         {"model": instance_id, "stream": False, "keep_alive": 0})
    except errors.LLMBenchError:
        return False
    return True
