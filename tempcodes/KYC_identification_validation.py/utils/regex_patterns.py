import re

AADHAAR_RE = re.compile(r"^\d{4}\s\d{4}\s\d{4}$")
AADHAAR_LOOSE_RE = re.compile(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b")
PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")
ACCOUNT_RE = re.compile(r"^\d{6,18}$")
DATE_RE = re.compile(r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b")


def normalize_aadhaar(value: str) -> str:
    if not value:
        return value
    digits = re.sub(r"\D", "", value)
    if len(digits) == 12:
        return f"{digits[0:4]} {digits[4:8]} {digits[8:12]}"
    return value.strip()


def normalize_pan(value: str) -> str:
    return value.strip().upper() if value else value


def normalize_ifsc(value: str) -> str:
    return value.strip().upper().replace(" ", "") if value else value
