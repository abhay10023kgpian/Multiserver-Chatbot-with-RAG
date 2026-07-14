"""Regex + fuzzy validation layer."""
import logging
from typing import Dict, Any, Optional

from rapidfuzz import fuzz

from utils.regex_patterns import (
    AADHAAR_RE, PAN_RE, IFSC_RE, ACCOUNT_RE,
    normalize_aadhaar, normalize_pan, normalize_ifsc,
)

logger = logging.getLogger(__name__)


class ValidationService:
    def validate(self, data: Dict[str, Any], expected_name: Optional[str] = None) -> Dict[str, Any]:
        errors = []
        result: Dict[str, Any] = {
            "aadhaar_valid": None,
            "pan_valid": None,
            "ifsc_valid": None,
            "account_valid": None,
            "name_match_score": None,
            "errors": errors,
        }

        if data.get("aadhaar_number"):
            normalized = normalize_aadhaar(data["aadhaar_number"])
            data["aadhaar_number"] = normalized
            result["aadhaar_valid"] = bool(AADHAAR_RE.match(normalized))
            if not result["aadhaar_valid"]:
                errors.append("Invalid Aadhaar format")

        if data.get("pan_number"):
            normalized = normalize_pan(data["pan_number"])
            data["pan_number"] = normalized
            result["pan_valid"] = bool(PAN_RE.match(normalized))
            if not result["pan_valid"]:
                errors.append("Invalid PAN format")

        if data.get("ifsc"):
            normalized = normalize_ifsc(data["ifsc"])
            data["ifsc"] = normalized
            result["ifsc_valid"] = bool(IFSC_RE.match(normalized))
            if not result["ifsc_valid"]:
                errors.append("Invalid IFSC format")

        if data.get("account_number"):
            acct = str(data["account_number"]).replace(" ", "")
            data["account_number"] = acct
            result["account_valid"] = bool(ACCOUNT_RE.match(acct))
            if not result["account_valid"]:
                errors.append("Invalid account number format")

        if expected_name and data.get("name"):
            result["name_match_score"] = float(fuzz.token_set_ratio(expected_name, data["name"]))

        return result

    @staticmethod
    def fuzzy_match(a: str, b: str) -> float:
        """Helper for general fuzzy comparisons (e.g. merchant name matching)."""
        return float(fuzz.token_set_ratio(a or "", b or ""))
