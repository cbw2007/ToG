import json
import os
import re
import time
from urllib.parse import urlsplit

from openai import APIError, OpenAI


OPENAI_BASE_URL = "https://api.openai.com/v1"
LOCAL_BASE_URL = "http://localhost:7788/v1"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant"
FINANCE_SYSTEM_PROMPT = "你是一个专业的中文金融助手，被设计用于以JSON形式回答问题."


class LLMClient:
    def __init__(self, models, api_base=None, api_key=None, *, trace=None):
        self.trace = trace
        configured_base = api_base or os.getenv("TOG_API_BASE")
        self.use_legacy_local = not configured_base
        self.local_client = None
        self.local_model = None
        self.remote_client = None
        self.native_openai = False

        if all(self.is_local(model) for model in models):
            return

        base_url = (configured_base or OPENAI_BASE_URL).strip().rstrip("/")
        try:
            url = urlsplit(base_url)
            port = url.port
        except ValueError:
            raise ValueError("Invalid API base URL.") from None
        if (
            url.scheme not in {"http", "https"} or not url.hostname
            or url.username is not None or url.query or url.fragment
        ):
            raise ValueError("API base must be an HTTP(S) URL including the API version path.")

        api_key = api_key or os.getenv("TOG_API_KEY")
        key_env = "TOG_API_KEY"
        if url.scheme == "https" and port in (None, 443):
            if url.hostname == "openrouter.ai":
                key_env = "OPENROUTER_API_KEY"
            elif url.hostname == "api.openai.com":
                key_env = "OPENAI_API_KEY"
                self.native_openai = True
        api_key = api_key or os.getenv(key_env)
        if not api_key or not api_key.strip():
            raise ValueError(f"Missing API key. Set --api-key or {key_env}.")

        self.remote_client = OpenAI(api_key=api_key.strip(), base_url=base_url)

    def is_local(self, model):
        return self.use_legacy_local and model == "llama"

    def _request(self, prompt, temperature, max_tokens, model, system_prompt, n=1, json_mode=False):
        local = self.is_local(model)
        budget = max_tokens
        for attempt in (1, 2, 3, 4):
            started = time.monotonic()
            params = {"model": model}
            try:
                if local and self.local_client is None:
                    client = OpenAI(api_key="EMPTY", base_url=LOCAL_BASE_URL)
                    models = client.models.list().data
                    if not models:
                        raise RuntimeError("The local LLM server returned no models.")
                    self.local_client = client
                    self.local_model = models[0].id

                client = self.local_client if local else self.remote_client
                params = {
                    "model": self.local_model if local else model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": temperature,
                }
                if budget is not None:
                    params["max_tokens"] = budget
                if json_mode and self.native_openai and not local:
                    params["response_format"] = {"type": "json_object"}
                if n > 1:
                    params["n"] = n
                response = client.chat.completions.create(**params)
            except APIError as error:
                status = getattr(error, "status_code", None)
                if self.trace:
                    self.trace.record("chat", started, params, attempt=attempt,
                                      error=type(error).__name__, http_status=status)
                if status in (401, 403):
                    raise RuntimeError(f"LLM authentication or authorization failed (HTTP {status}).") from None
                detail = f"HTTP {status}" if status is not None else type(error).__name__
                raise RuntimeError(f"LLM request failed ({detail}).") from None

            choices = getattr(response, "choices", None) or []
            contents = [choice.message.content for choice in choices]
            valid = len(contents) == n and all(isinstance(text, str) and text.strip() for text in contents)
            if self.trace:
                self.trace.record("chat", started, params, attempt=attempt, valid=valid,
                                  response=response.model_dump(mode="json"))
            self._log_usage(model, prompt, response, started, attempt, budget)
            if valid:
                return contents
            if attempt < 4 and budget is not None:
                # Thinking models can spend the whole budget on reasoning and
                # return an empty body; retry with a progressively larger budget.
                budget = min(budget * 4, 4096)
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"LLM response did not contain {n} text completion(s).")

    def _log_usage(self, model, prompt, response, started, attempt, budget):
        path = os.getenv("TOG_USAGE_LOG")
        if not path:
            return
        usage = getattr(response, "usage", None)
        record = {
            "ts": round(time.time(), 3),
            "model": model,
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
            "attempt": attempt,
            "max_tokens": budget,
            "prompt_chars": len(prompt),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "cost": getattr(usage, "cost", None),
        }
        try:
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def complete(self, prompt, temperature, max_tokens, model, *, system_prompt=DEFAULT_SYSTEM_PROMPT):
        return self._request(prompt, temperature, max_tokens, model, system_prompt)[0]

    def complete_json(self, prompt, temperature, max_tokens, model, *, system_prompt=DEFAULT_SYSTEM_PROMPT):
        system_prompt += "\nReturn only a valid JSON object."
        return self._request(prompt, temperature, max_tokens, model, system_prompt, json_mode=True)[0]

    def sample(self, prompt, temperature, max_tokens, model, count):
        if self.native_openai or self.is_local(model):
            return self._request(prompt, temperature, max_tokens, model, DEFAULT_SYSTEM_PROMPT, n=count)
        return [self.complete(prompt, temperature, max_tokens, model) for _ in range(count)]


def parse_json_object(text):
    text = text.strip()
    output = re.search(r"^\s*Output:\s*", text, re.IGNORECASE | re.MULTILINE)
    if output:
        text = text[output.end():].strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fence:
        text = fence.group(1)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result
