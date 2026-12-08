"""A small client for the annotator VLM, served by vLLM behind an OpenAI-compatible API."""

from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .config import MODEL

T = TypeVar("T", bound=BaseModel)


class VLM:
    """Chat with the server.

    :param endpoint: Base URL of the server, for example ``http://localhost:8000/v1``.
    :param model: Name of the served model.
    :param timeout: Seconds before a request is given up on.
    """

    def __init__(self, endpoint: str, model: str = MODEL, timeout: float = 600) -> None:
        self.client = OpenAI(base_url=endpoint, api_key="unused", timeout=timeout)
        self.model = model

    def chat(
        self, messages: list[dict], max_tokens: int = 2048, temperature: float | None = None
    ) -> str:
        """The reply to a conversation in OpenAI message format."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    def chat_json(
        self,
        messages: list[dict],
        schema: type[T],
        max_tokens: int = 2048,
        temperature: float | None = None,
    ) -> T | None:
        """The reply, decoded under a JSON schema; ``None`` if it does not validate."""
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
        }
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body={"response_format": response_format},
        )
        try:
            return schema.model_validate_json(response.choices[0].message.content or "")
        except ValidationError:
            return None
