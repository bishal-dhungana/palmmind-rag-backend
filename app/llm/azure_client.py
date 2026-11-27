"""Azure OpenAI client: chat completions and embeddings over plain HTTP.

This module talks to the Azure AI Foundry (Azure OpenAI) REST API with
httpx. There is no LangChain and no OpenAI SDK here on purpose: the whole
client is ~100 lines, so the owner can read it and explain every call.

Two things to know about the HTTP calls:

* GPT-6.2 Astra is a reasoning model, so the chat call sends no
  ``temperature`` and no ``max_tokens`` -- only ``max_completion_tokens``.
  Sending ``temperature`` would be rejected by the API.
* The API key travels in the ``api-key`` header, which is how Azure OpenAI
  authenticates. The key comes from the AZURE_OPENAI_API_KEY environment
  variable and is never logged or written anywhere.

Proxy note (sandbox quirk, harmless elsewhere): httpx is created with
``trust_env=False`` because this sandbox's NO_PROXY list contains bracketed
IPv6 entries (``[::1]``) that httpx's proxy parser rejects. The proxy, if
one is configured, is read explicitly from HTTPS_PROXY. ``verify`` honours
SSL_CA_BUNDLE so a sandbox that terminates TLS at an egress proxy can point
at the system CA bundle. On a normal machine both env vars are unset and
the client just connects directly with default certificate verification.
"""

from __future__ import annotations

import json
import os
from typing import Any, Protocol

import httpx


class AzureOpenAIError(RuntimeError):
    """Raised when Azure OpenAI returns an error or an unreadable reply."""


class LLMClient(Protocol):
    """The small interface the rest of the app needs from any LLM provider.

    Tests swap in a stub that implements this same protocol, so the RAG and
    booking logic can be tested without calling Azure.
    """

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_completion_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Return the assistant's reply text for a list of chat messages."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, in input order."""


class AzureOpenAIClient:
    """Thin httpx wrapper around the Azure OpenAI chat + embeddings APIs."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str,
        api_version: str,
        chat_deployment: str,
        embedding_deployment: str,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """``transport`` exists only for tests (httpx.MockTransport)."""
        if not api_key:
            raise ValueError("AZURE_OPENAI_API_KEY is not set")
        self._endpoint = endpoint.rstrip("/")
        self._api_version = api_version
        self._chat_deployment = chat_deployment
        self._embedding_deployment = embedding_deployment
        # A test transport replaces the network entirely; in that case no
        # proxy is used either (httpx would otherwise route through the
        # proxy mount and ignore the test transport).
        proxy = None
        if transport is None:
            proxy = (
                os.environ.get("HTTPS_PROXY")
                or os.environ.get("https_proxy")
                or None
            )
        self._client = httpx.Client(
            trust_env=False,
            proxy=proxy,
            verify=os.environ.get("SSL_CA_BUNDLE", True),
            timeout=timeout,
            transport=transport,
            headers={"api-key": api_key, "Content-Type": "application/json"},
        )

    def _url(self, deployment: str, kind: str) -> str:
        return (
            f"{self._endpoint}/openai/deployments/{deployment}/{kind}"
            f"?api-version={self._api_version}"
        )

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_completion_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Call chat completions and return the assistant's reply text."""
        body: dict[str, Any] = {
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
        }
        if response_format is not None:
            body["response_format"] = response_format
        response = self._client.post(self._url(self._chat_deployment, "chat/completions"), json=body)
        if response.status_code != 200:
            raise AzureOpenAIError(
                f"chat completions failed ({response.status_code}): "
                f"{response.text[:500]}"
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise AzureOpenAIError(f"unexpected chat response: {response.text[:500]}") from exc
        if content is None:
            raise AzureOpenAIError("chat response had no content")
        return content

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Call the embeddings API; one vector per input text, in order."""
        if not texts:
            return []
        body = {"input": texts}
        response = self._client.post(
            self._url(self._embedding_deployment, "embeddings"), json=body
        )
        if response.status_code != 200:
            raise AzureOpenAIError(
                f"embeddings failed ({response.status_code}): {response.text[:500]}"
            )
        try:
            data = response.json()["data"]
        except (KeyError, ValueError) as exc:
            raise AzureOpenAIError(f"unexpected embeddings response: {response.text[:500]}") from exc
        # The API returns results sorted by index; sort explicitly to be safe.
        vectors = [None] * len(texts)
        for item in data:
            vectors[item["index"]] = item["embedding"]
        if any(v is None for v in vectors):
            raise AzureOpenAIError("embeddings response was missing a vector")
        return vectors

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()


def parse_json_reply(text: str) -> dict[str, Any]:
    """Parse a JSON object out of an LLM reply, tolerating code fences.

    GPT-6.2 Astra in JSON mode returns bare JSON, but this also handles the
    common case where a model wraps it in ```json ... ``` fences.
    """
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        lines = [line for line in lines if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("LLM reply was not a JSON object")
    return value
