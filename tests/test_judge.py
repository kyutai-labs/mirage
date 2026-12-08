import json
from types import SimpleNamespace

from eval.score import judge
from eval.score.judge import Judge

MESSAGES = [{"role": "user", "content": "Question: what is shown?\nPredicted Answer: a dog"}]


class FakeOpenAI:
    """Stands in for the client; records each request and answers with a fixed reply."""

    requests: list[dict] = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        FakeOpenAI.requests.append(kwargs)
        message = SimpleNamespace(content="<think>skip</think>2")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def test_a_cached_request_never_calls_the_api(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(FakeOpenAI, "requests", [])
    replay = tmp_path / "replay.jsonl"
    key = Judge(tmp_path / "unused.jsonl").key(MESSAGES)
    replay.write_text(json.dumps({"key": key, "content": "3"}) + "\n")

    reply = Judge(tmp_path / "cache.jsonl", replay_cache=replay)(MESSAGES)

    assert reply == "3"
    assert FakeOpenAI.requests == []


def test_a_miss_calls_the_api_with_the_openrouter_id(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(judge, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(FakeOpenAI, "requests", [])
    cache = tmp_path / "cache.jsonl"

    reply = Judge(cache, replay_cache=tmp_path / "missing.jsonl")(MESSAGES)

    assert reply == "2"
    (request,) = FakeOpenAI.requests
    assert request["model"] == "qwen/qwen3-32b"
    assert request["messages"] == MESSAGES
    row = json.loads(cache.read_text())
    assert row["key"] == Judge(cache).key(MESSAGES)
    assert row["content"] == "2"


def test_the_cache_key_keeps_the_paper_model_id(tmp_path):
    assert judge.MODEL == "Qwen/Qwen3-32B"
    assert Judge(tmp_path / "cache.jsonl").model == "Qwen/Qwen3-32B"


def test_a_verdict_under_the_endpoint_id_is_a_hit(tmp_path, monkeypatch):
    monkeypatch.setattr(judge, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(FakeOpenAI, "requests", [])
    replay = tmp_path / "replay.jsonl"
    endpoint_key = Judge(tmp_path / "unused.jsonl", model="qwen/qwen3-32b").key(MESSAGES)
    replay.write_text(json.dumps({"key": endpoint_key, "content": "1"}) + "\n")
    cache = tmp_path / "cache.jsonl"

    reply = Judge(cache, replay_cache=replay)(MESSAGES)

    assert reply == "1"
    assert FakeOpenAI.requests == []
    assert not cache.exists()


def test_an_answer_without_choices_is_retried(tmp_path, monkeypatch):
    """OpenRouter returns a provider error as a response with no choice, not as an exception."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(judge.time, "sleep", lambda seconds: None)
    replies = iter([SimpleNamespace(choices=None), None])

    class FlakyOpenAI(FakeOpenAI):
        def create(self, **kwargs):
            return next(replies) or super().create(**kwargs)

    monkeypatch.setattr(judge, "OpenAI", FlakyOpenAI)
    monkeypatch.setattr(FakeOpenAI, "requests", [])

    assert Judge(tmp_path / "cache.jsonl", replay_cache=tmp_path / "missing.jsonl")(MESSAGES) == "2"
