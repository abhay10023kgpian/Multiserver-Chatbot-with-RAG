"""FastAPI entrypoint for the KYC document verification MVP."""
import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# Load env from tempcodes/.env (parent of this package)
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

from schemas.document_schema import (  # noqa: E402
    ExtractedDocument, ExtractResponse, LayoutResult, Region, ValidationResult,
)
from services.extraction_service import ExtractionService  # noqa: E402

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s :: %(message)s",
)
logger = logging.getLogger("kyc")

app = FastAPI(
    title="KYC Document Verification MVP",
    version="0.1.0",
    description="Lightweight Aadhaar / PAN / Bank-mandate / Cheque extraction with GPT-4o vision.",
)

# Allow the standalone HTML file (opened from disk) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

extraction = ExtractionService()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
async def extract(
    file: UploadFile = File(...),
    expected_name: Optional[str] = Form(default=None),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image uploads are supported")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file upload")

    try:
        result = extraction.process(image_bytes, expected_name=expected_name)
    except Exception as e:  # noqa: BLE001
        logger.exception("Extraction failed")
        raise HTTPException(status_code=500, detail=f"Extraction failed: {e}")

    layout_regions = [Region(**r) for r in result["layout"].get("regions", [])]
    return ExtractResponse(
        success=True,
        document_type=result["document_type"],
        extracted_data=ExtractedDocument(**result["extracted_data"]),
        layout=LayoutResult(regions=layout_regions),
        validation=ValidationResult(**result["validation"]),
        confidence=result["confidence"],
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
