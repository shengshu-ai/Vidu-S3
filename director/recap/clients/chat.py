"""Generic OpenAI-compatible HTTP transport for Recap."""

import logging

import requests

logger = logging.getLogger(__name__)


class HttpChatClient:
    """Callable OpenAI-compatible ``chat/completions`` client."""

    def __init__(
        self,
        *,
        endpoint,
        model,
        api_key=None,
        headers=None,
        extra_body=None,
        session=None,
        timeout=60,
        temperature=0,
    ):
        if not endpoint:
            raise ValueError("HttpChatClient requires endpoint")
        if not model:
            raise ValueError("HttpChatClient requires model")
        self.endpoint = endpoint
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.timeout = timeout
        self.temperature = temperature
        self.session = session or requests.Session()
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.headers.update(headers or {})

    def __call__(self, messages, max_tokens=512):
        body = {
            **self.extra_body,
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        try:
            response = self.session.post(
                self.endpoint,
                json=body,
                headers=dict(self.headers),
                timeout=self.timeout,
                allow_redirects=False,
            )
            if 300 <= getattr(response, "status_code", 200) < 400:
                raise RuntimeError("chat provider redirects are not allowed")
            response.raise_for_status()
            payload = response.json()
            request_id = response.headers.get("x-request-id") or payload.get("id")
            content = payload["choices"][0]["message"]["content"]
            return content, payload.get("usage", {}), request_id
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning(
                "recap chat request failed model=%s error=%s status=%s",
                self.model,
                type(exc).__name__,
                status,
            )
            detail = f"{type(exc).__name__}"
            if status is not None:
                detail = f"{detail} (HTTP {status})"
            raise RuntimeError(f"HTTP chat request failed: {detail}") from exc
