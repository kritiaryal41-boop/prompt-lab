from types import SimpleNamespace

from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_home_serves_prompt_lab():
    response = client.get("/")

    assert response.status_code == 200
    assert "Prompt Lab" in response.text


def test_generation_streams_text_and_metadata(monkeypatch):
    seen = {}

    class FakeModels:
        def generate_content_stream(self, *, model, contents, config):
            seen["model"] = model
            seen["contents"] = contents
            seen["config"] = config
            yield SimpleNamespace(
                text="Hello",
                usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=4),
            )
            yield SimpleNamespace(
                text=" there",
                usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=4),
            )

    class FakeClient:
        def __init__(self, *, api_key):
            seen["api_key"] = api_key
            self.models = FakeModels()

        def close(self):
            seen["closed"] = True

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(main.genai, "Client", FakeClient)
    response = client.post(
        "/api/generate",
        json={
            "system_instruction": "Be concise.",
            "prompt": "Say hello",
            "temperature": 0.2,
            "max_tokens": 64,
        },
    )

    assert response.status_code == 200
    assert 'event: chunk\ndata: {"text": "Hello"}' in response.text
    assert 'event: chunk\ndata: {"text": " there"}' in response.text
    assert '"input_tokens": 12' in response.text
    assert '"output_tokens": 4' in response.text
    assert seen["api_key"] == "test-key"
    assert seen["contents"] == "Say hello"
    assert seen["config"].system_instruction == "Be concise."
    assert seen["config"].temperature == 0.2
    assert seen["config"].max_output_tokens == 64
    assert seen["closed"] is True


def test_generation_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    response = client.post("/api/generate", json={"prompt": "Say hello"})

    assert response.status_code == 503
    assert "GEMINI_API_KEY" in response.json()["detail"]


def test_temperature_must_be_within_range():
    response = client.post("/api/generate", json={"prompt": "Say hello", "temperature": 1.1})

    assert response.status_code == 422
