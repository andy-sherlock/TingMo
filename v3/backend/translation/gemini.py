"""Gemini backend — Google AI API (non-OpenAI format, needs _call_api override)."""
import json, urllib.request, time
from .base import LLMBackend, TranslationResult


class GeminiBackend(LLMBackend):
    platform = "gemini"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        self._key = api_key
        self._model = model

    @property
    def name(self) -> str:
        return f"Gemini({self._model})"

    @property
    def _api_url(self) -> str:
        # Not used — _call_api overridden for Gemini's unique URL format
        return ""

    def _build_headers(self) -> dict:
        return {"Content-Type": "application/json", "x-goog-api-key": self._key}

    def _build_body(self, prompt: str, max_tokens: int) -> bytes:
        return json.dumps({
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }).encode()

    @property
    def _generate_url(self) -> str:
        return (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self._model}:generateContent"
        )

    def _call_api_raw(self, prompt: str, max_tokens: int = 8192) -> tuple:
        body = self._build_body(prompt, max_tokens)
        req = urllib.request.Request(self._generate_url, data=body, headers=self._build_headers())
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
            return self._parse_reply(data), data

    def _call_api(self, prompt: str, max_tokens: int = 8192) -> str:
        text, _ = self._call_api_raw(prompt, max_tokens)
        return text

    def translate_raw_json(self, prompt: str, system_prompt: str = None) -> str:
        """P519：断句/润色走 Gemini 自己的格式（原先套 OpenAI 格式、地址为空，必然失败）。
        背景说明并进正文；Gemini 有 JSON 开关（responseMimeType），保留；随机程度同原断句 0.1。"""
        text = "\n\n".join(part for part in (system_prompt, prompt) if part)
        body = json.dumps({
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "maxOutputTokens": 8192,
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }).encode()
        req = urllib.request.Request(self._generate_url, data=body, headers=self._build_headers())
        with urllib.request.urlopen(req, timeout=120) as resp:
            return self._parse_reply(json.loads(resp.read().decode()))

    def _extract_tokens(self, response_data: dict) -> dict | None:
        if response_data is None:
            return None
        usage = response_data.get("usageMetadata")
        if usage:
            return {
                "input_tokens": usage.get("promptTokenCount", 0),
                "output_tokens": usage.get("candidatesTokenCount", 0),
            }
        return None

    def _call_api_parse(self, data: dict) -> str:
        return data["candidates"][0]["content"]["parts"][0]["text"]

    def understand_context(self, full_text: str) -> str:
        prompt = (
            "Read the following complete video transcript. Understand the topic, "
            "characters, tone, and key terminology. Do NOT translate. "
            "Write a brief context summary (in Chinese).\n\n"
            f"{full_text}"
        )
        try:
            return self._call_api(prompt, max_tokens=1024)
        except Exception:
            return ""
