"""GPT-4o vision based OCR + structured extraction."""
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, Any

import httpx
from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI

from utils.image_utils import to_base64_png

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "extraction_prompt.txt"


class OCRService:
    def __init__(self):
        verify_ssl = os.getenv("VERIFY_SSL", "false").lower() == "true"
        self.llm = AzureChatOpenAI(
            azure_deployment=os.getenv("AZURE_DEPLOYMENT", "gpt-4o"),
            azure_endpoint=os.getenv(
                "AZURE_ENDPOINT",
                "https://pinelabs-ai-ml-uat-openai.cognitiveservices.azure.com/",
            ),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            http_client=httpx.Client(verify=verify_ssl),
            temperature=0,
        )
        self.prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def extract(self, image_bytes: bytes) -> Dict[str, Any]:
        """Call GPT-4o vision and return parsed JSON dict."""
        b64 = to_base64_png(image_bytes)
        message = HumanMessage(
            content=[
                {"type": "text", "text": self.prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ]
        )
        logger.info("Invoking GPT-4o vision for extraction")
        response = self.llm.invoke([message])
        content = response.content if isinstance(response.content, str) else str(response.content)
        return self._parse_json(content)

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        cleaned = text.strip()
        # Strip markdown fences if model adds them despite instructions
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Last resort: grab the first {...} block
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError as e:
                    logger.error("JSON parse failed: %s", e)
            return {"raw_text": text, "document_type": "unknown"}
