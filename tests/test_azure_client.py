"""Tests for the Azure OpenAI client, using httpx.MockTransport.

These prove the request shape (URL, header, body) without calling Azure:
* chat posts to the right deployment URL with the api-key header;
* no ``temperature`` / ``max_tokens`` is sent (reasoning models reject them);
* embeddings returns vectors in input order.
"""

import httpx

from app.llm.azure_client import AzureOpenAIClient


def _client(handler):
    return AzureOpenAIClient(
        endpoint="https://example.openai.azure.com",
        api_key="test-key",
        api_version="2024-10-21",
        chat_deployment="gpt-6.2-astra",
        embedding_deployment="text-embedding-3-large",
        transport=httpx.MockTransport(handler),
    )


def test_chat_posts_correct_shape():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["api_key"] = request.headers.get("api-key")
        import json

        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Hello there."}}]}
        )

    client = _client(handler)
    reply = client.chat([{"role": "user", "content": "Hi"}], max_completion_tokens=50)

    assert reply == "Hello there."
    assert seen["url"] == (
        "https://example.openai.azure.com/openai/deployments/gpt-6.2-astra"
        "/chat/completions?api-version=2024-10-21"
    )
    assert seen["api_key"] == "test-key"
    assert seen["body"]["messages"] == [{"role": "user", "content": "Hi"}]
    assert seen["body"]["max_completion_tokens"] == 50
    assert "temperature" not in seen["body"]
    assert "max_tokens" not in seen["body"]


def test_chat_json_mode_forwards_response_format():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "{}"}}]}
        )

    client = _client(handler)
    client.chat(
        [{"role": "user", "content": "extract"}],
        response_format={"type": "json_object"},
    )
    assert seen["body"]["response_format"] == {"type": "json_object"}


def test_embed_returns_vectors_in_input_order():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2, 0.3]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ]
            },
        )

    client = _client(handler)
    vectors = client.embed(["first", "second"])
    assert vectors == [[0.1, 0.2], [0.2, 0.3]]


def test_chat_raises_on_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    client = _client(handler)
    import pytest

    from app.llm.azure_client import AzureOpenAIError

    with pytest.raises(AzureOpenAIError, match="401"):
        client.chat([{"role": "user", "content": "Hi"}])
