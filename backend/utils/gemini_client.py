"""Gemini Developer API adapter for the research agents.

Uses GEMINI_API_KEY and the google-genai SDK directly. It intentionally does
not fall back to Vertex AI, which requires different credentials and setup.
"""

import os
from types import SimpleNamespace
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def create_llm(
    model_name: Optional[str] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
) -> object:
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Set it in .env locally or in Streamlit Secrets."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Google Gen AI SDK is missing. Run: python -m pip install -U google-genai"
        ) from exc

    model = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    api_version = os.getenv("GOOGLE_GENAI_API_VERSION", "v1beta")
    client = genai.Client(
        api_key=key,
        http_options=types.HttpOptions(api_version=api_version),
    )

    class GeminiAdapter:
        def __init__(self):
            self.model = model

        def invoke(self, messages):
            # Keep compatibility with existing LangChain System/Human messages.
            if isinstance(messages, str):
                prompt = messages
            else:
                prompt = "\n\n".join(
                    f"{getattr(m, 'type', 'user').upper()}: {getattr(m, 'content', str(m))}"
                    for m in messages
                )
            kwargs = {}
            if temperature is not None:
                kwargs["config"] = types.GenerateContentConfig(temperature=temperature)
            try:
                response = client.models.generate_content(
                    model=self.model, contents=prompt, **kwargs
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Gemini generateContent failed for model '{self.model}' "
                    f"(API {api_version}): {exc}"
                ) from exc
            return SimpleNamespace(content=response.text or "")

    return GeminiAdapter()
