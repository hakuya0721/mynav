import os
import base64
import logging
from typing import List, Optional

import cv2
import numpy as np

try:
    # OpenAI-compatible client (works for vLLM, OpenAI, many gateways)
    from openai import OpenAI
except Exception as e:  # pragma: no cover
    OpenAI = None


def encode_image(image: np.ndarray) -> str:
    """
    Encode a BGR/RGB numpy image to base64 PNG string (no header).
    """
    if image is None:
        raise ValueError("encode_image got None image")
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("cv2.imencode failed")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def build_mm_content(images: List[np.ndarray], text_prompt: str):
    """
    Build OpenAI-compatible multimodal 'content' list:
      [{"type":"text","text":...}, {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}...]
    """
    mm = [{"type": "text", "text": text_prompt}]
    for img in images:
        if img is None:
            continue
        b64 = encode_image(img)
        mm.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )
    return mm


class OpenAIVLM:
    """
    OpenAI-compatible VLM wrapper.
    Works with:
      - vLLM OpenAI server (e.g. base_url=http://HOST:PORT/v1, api_key=EMPTY)
      - OpenAI API
      - other OpenAI-compatible gateways
    """

    def __init__(
        self,
        model: str,
        system_instruction: str = "",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 500,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        if OpenAI is None:
            raise ImportError("openai package is required for OpenAIVLM")

        self.name = model
        self.system_instruction = system_instruction
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p

        # Prefer standard OpenAI-style env vars, fall back to GEMINI_* for backward compat.
        api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "EMPTY"
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("GEMINI_BASE_URL")

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.spend = 0  # token-based accounting (if provided by backend)

    def _update_spend(self, response):
        try:
            usage = getattr(response, "usage", None)
            if usage is None:
                return
            # Some backends return dict-like usage
            pt = getattr(usage, "prompt_tokens", None) or usage.get("prompt_tokens", 0)
            ct = getattr(usage, "completion_tokens", None) or usage.get("completion_tokens", 0)
            self.spend += int(pt) + int(ct)
        except Exception:
            pass

    def call_chat(self, images: List[np.ndarray], text_prompt: str) -> str:
        mm_content = build_mm_content(images, text_prompt)
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=[
                    {"role": "system", "content": self.system_instruction},
                    {"role": "user", "content": mm_content},
                ],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=False,
            )
            self._update_spend(response)
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"VLM API ERROR: {e}")
            return "VLM API ERROR"

    def call(self, images: List[np.ndarray], text_prompt: str) -> str:
        mm_content = build_mm_content(images, text_prompt)
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=[{"role": "user", "content": mm_content}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                stream=False,
            )
            self._update_spend(response)
            return response.choices[0].message.content
        except Exception as e:
            logging.error(f"VLM API ERROR: {e}")
            return "VLM API ERROR"

    def reset(self):
        pass

    def get_spend(self):
        return self.spend


# Backward-compatible aliases (so you don't need to change YAML/model_cls immediately)
QwenVLM = OpenAIVLM
GeminiVLM = OpenAIVLM
VLM = OpenAIVLM
