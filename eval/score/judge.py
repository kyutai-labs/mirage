"""The language model that judges ProactiveVideoQA replies, called through OpenRouter.

The judge is Qwen3-32B, reached through an OpenAI-compatible chat endpoint, by default OpenRouter
(key in the environment variable ``OPENROUTER_API_KEY``). Every judgement is kept in a JSON lines
file under the hash of the exact request, so that scoring again, or scoring on another machine,
asks the judge nothing and gives the same number. The judge samples, so a cache holds the verdicts
of one scoring run and should not be shared between runs that are to be compared.

* Thinking is off (``reasoning={"enabled": false}``): the score is read from the first character
  of the reply, which a reasoning block would replace. A ``<think>`` block that still comes back is
  removed.
* Sampling is the default of the model's ``generation_config.json``: temperature 0.6, top-p 0.95,
  top-k 20. OpenRouter applies no default, so the request states them.

The cache key hashes the model id, the messages and ``chat_template_kwargs={"enable_thinking":
false}``, the thinking switch of vLLM. The model id is the paper's, ``Qwen/Qwen3-32B``, so that the
verdicts of the paper in ``eval/judge_cache/`` are hits. A request that misses them is sent to
OpenRouter as ``qwen/qwen3-32b``.
"""

import hashlib
import json
import os
import re
import time
from pathlib import Path

from openai import OpenAI

BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "Qwen/Qwen3-32B"

#: The id each judge model is requested under on the endpoint, when it differs from the model's
ENDPOINT_MODELS = {MODEL: "qwen/qwen3-32b"}

#: Part of every cache key, besides the model and the messages (vLLM's thinking switch)
CACHE_KEY_OPTIONS = {"chat_template_kwargs": {"enable_thinking": False}}

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class Judge:
    """Answers chat messages with the judge model, from the cache when it has been asked before.

    :param cache_path: JSON lines file of ``{"key", "content"}``, appended to as the judge answers
    :param model: Model id, which keys the cache; ``ENDPOINT_MODELS`` maps it to the endpoint's id
    :param base_url: OpenAI-compatible endpoint, its key read from ``OPENROUTER_API_KEY``
    :param replay_cache: Read-only JSON lines file of verdicts, read before ``cache_path``
    """

    def __init__(
        self,
        cache_path: str | Path,
        model: str = MODEL,
        base_url: str = BASE_URL,
        replay_cache: str | Path | None = None,
    ):
        self.model = model
        self.base_url = base_url
        self.cache_path = Path(cache_path)
        self.cache = {}
        for path in (replay_cache, self.cache_path):
            if path is not None and Path(path).exists():
                rows = (json.loads(line) for line in Path(path).read_text().splitlines() if line)
                self.cache |= {row["key"]: row["content"] for row in rows}

    def key(self, messages: list[dict[str, str]], model: str | None = None) -> str:
        """The hash a verdict is stored under: the model, the messages and the thinking switch."""
        request = {"model": model or self.model, "messages": messages, "options": CACHE_KEY_OPTIONS}
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def __call__(self, messages: list[dict[str, str]]) -> str:
        """The judge's reply to the messages."""
        key = self.key(messages)
        if key not in self.cache:
            endpoint_key = self.key(messages, ENDPOINT_MODELS.get(self.model, self.model))
            if endpoint_key in self.cache:
                self.cache[key] = self.cache[endpoint_key]
                return self.cache[key]
            self.cache[key] = self.ask(messages)
            with self.cache_path.open("a") as cache_file:
                cache_file.write(json.dumps({"key": key, "content": self.cache[key]}) + "\n")
        return self.cache[key]

    def ask(self, messages: list[dict[str, str]], attempts: int = 5) -> str:
        """One request to the endpoint (the client retries 4 times on a connection or HTTP error).

        :param attempts: Requests to try when the endpoint answers without a choice (OpenRouter
            returns its provider errors that way, with no exception).
        """
        client = OpenAI(
            base_url=self.base_url, api_key=os.environ["OPENROUTER_API_KEY"], max_retries=4
        )
        for attempt in range(attempts):
            response = client.chat.completions.create(
                model=ENDPOINT_MODELS.get(self.model, self.model),
                messages=messages,
                temperature=0.6,
                top_p=0.95,
                extra_body={"top_k": 20, "reasoning": {"enabled": False}},
            )
            if response.choices:
                return THINK_BLOCK.sub("", response.choices[0].message.content or "").strip()
            if attempt + 1 < attempts:
                time.sleep(2**attempt)
        raise RuntimeError(f"the judge returned no answer {attempts} times: {response}")
