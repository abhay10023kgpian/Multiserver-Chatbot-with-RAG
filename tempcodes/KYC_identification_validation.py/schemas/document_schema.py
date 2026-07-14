from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class ExtractedDocument(BaseModel):
    document_type: str = "unknown"
    name: Optional[str] = None
    dob: Optional[str] = None
    aadhaar_number: Optional[str] = None
    pan_number: Optional[str] = None
    account_number: Optional[str] = None
    ifsc: Optional[str] = None
    bank_name: Optional[str] = None
    checkboxes: List[str] = Field(default_factory=list)
    signature_present: bool = False
    raw_text: Optional[str] = None


class Region(BaseModel):
    type: str
    x: int
    y: int
    w: int
    h: int


class LayoutResult(BaseModel):
    regions: List[Region] = Field(default_factory=list)


class ValidationResult(BaseModel):
    aadhaar_valid: Optional[bool] = None
    pan_valid: Optional[bool] = None
    ifsc_valid: Optional[bool] = None
    account_valid: Optional[bool] = None
    name_match_score: Optional[float] = None
    errors: List[str] = Field(default_factory=list)


class ExtractResponse(BaseModel):
    success: bool
    document_type: str
    extracted_data: ExtractedDocument
    layout: LayoutResult
    validation: ValidationResult
    confidence: float
    error: Optional[str] = None
