"""Orchestrates OCR -> doc-type heuristics -> layout -> validation -> confidence."""
import logging
from typing import Dict, Any, Optional

from services.layout_service import LayoutService
from services.ocr_service import OCRService
from services.validation_service import ValidationService

logger = logging.getLogger(__name__)


DOC_KEYWORDS = {
    "aadhaar": ["government of india", "unique identification", "aadhaar", "uidai", "vid"],
    "pan": ["permanent account number", "income tax department", "pan"],
    "bank_mandate": ["mandate", "ecs", "nach", "auto debit", "debit my account"],
    "cancelled_cheque": ["cancelled", "cancel", "a/c payee", "pay"],
}


class ExtractionService:
    def __init__(self):
        self.ocr = OCRService()
        self.layout = LayoutService()
        self.validator = ValidationService()

    def process(self, image_bytes: bytes, expected_name: Optional[str] = None) -> Dict[str, Any]:
        extracted = self.ocr.extract(image_bytes)

        # Reconcile / override document type with heuristic if model unsure
        doc_type = (extracted.get("document_type") or "unknown").lower()
        heuristic_type = self._classify(extracted)
        if doc_type == "unknown" and heuristic_type != "unknown":
            doc_type = heuristic_type
        extracted["document_type"] = doc_type

        layout = self.layout.detect(image_bytes)
        validation = self.validator.validate(extracted, expected_name=expected_name)
        confidence = self._confidence(extracted, validation)

        return {
            "document_type": doc_type,
            "extracted_data": extracted,
            "layout": layout,
            "validation": validation,
            "confidence": confidence,
        }

    @staticmethod
    def _classify(data: Dict[str, Any]) -> str:
        raw = (data.get("raw_text") or "").lower()
        scores = {k: sum(1 for kw in kws if kw in raw) for k, kws in DOC_KEYWORDS.items()}
        # Strong direct signals
        if data.get("aadhaar_number"):
            scores["aadhaar"] = scores.get("aadhaar", 0) + 2
        if data.get("pan_number"):
            scores["pan"] = scores.get("pan", 0) + 2
        if data.get("ifsc") and data.get("account_number"):
            scores["bank_mandate"] = scores.get("bank_mandate", 0) + 1
        best = max(scores, key=scores.get) if scores else "unknown"
        return best if scores.get(best, 0) > 0 else "unknown"

    @staticmethod
    def _confidence(data: Dict[str, Any], validation: Dict[str, Any]) -> float:
        """Crude confidence: ratio of populated key fields + validation pass rate."""
        key_fields = ["name", "dob", "aadhaar_number", "pan_number",
                      "account_number", "ifsc", "bank_name"]
        populated = sum(1 for k in key_fields if data.get(k))
        populated_ratio = populated / len(key_fields)

        checks = [v for k, v in validation.items()
                  if k.endswith("_valid") and v is not None]
        pass_ratio = (sum(1 for c in checks if c) / len(checks)) if checks else 1.0

        score = 0.5 * populated_ratio + 0.5 * pass_ratio
        # Floor at 0.3 when we got any structured output
        if data.get("raw_text") and score < 0.3:
            score = 0.3
        return round(score, 2)
