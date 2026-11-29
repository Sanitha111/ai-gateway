from unittest.mock import patch, AsyncMock, MagicMock
from fastapi.testclient import TestClient
import pytest
from main import app, calc_cost

client = TestClient(app)


def fake_groq_response():
    r = MagicMock()
    r.raise_for_status = MagicMock()
    r.json.return_value = {
        "choices": [{"message": {"content": "4"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    return r


def test_calc_cost():
    # 1 million input tokens of the cheap model should cost its input price
    assert calc_cost("openai/gpt-oss-20b", 1_000_000, 0) == pytest.approx(0.075)


def test_chat_success():
    fake_post = AsyncMock(return_value=fake_groq_response())
    with patch("httpx.AsyncClient.post", new=fake_post):
        res = client.post("/v1/chat", json={"prompt": "What is 2+2?"})
    data = res.json()
    assert data["status"] == "success"
    assert data["answer"] == "4"
    assert data["tokens"] == 15


def test_chat_error():
    fake_post = AsyncMock(side_effect=Exception("provider down"))
    with patch("httpx.AsyncClient.post", new=fake_post):
        res = client.post("/v1/chat", json={"prompt": "hi"})
    assert res.json()["status"] == "error"
    