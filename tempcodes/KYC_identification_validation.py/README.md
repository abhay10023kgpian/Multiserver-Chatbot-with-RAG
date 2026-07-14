# KYC Document Verification MVP

Lightweight FastAPI service that extracts structured data from Indian KYC
documents (Aadhaar, PAN, Bank mandate, Cancelled cheque) using **Azure OpenAI
GPT-4o Vision**, with OpenCV-based layout detection and regex/RapidFuzz
validation.

## Stack
- Python 3.11, FastAPI
- LangChain + AzureChatOpenAI (`gpt-4o`)
- OpenCV + Pillow (layout)
- Pydantic (schemas)
- RapidFuzz + Regex (validation)

## Project layout
```
KYC_identification_validation.py/
├── app.py
├── requirements.txt
├── .env.sample
├── services/
│   ├── ocr_service.py
│   ├── extraction_service.py
│   ├── validation_service.py
│   └── layout_service.py
├── prompts/
│   └── extraction_prompt.txt
├── schemas/
│   └── document_schema.py
├── utils/
│   ├── image_utils.py
│   └── regex_patterns.py
└── samples/test_docs/
```

## Setup

```powershell
cd KYC_identification_validation.py
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.sample .env   # then edit with your key
```

Set `AZURE_OPENAI_API_KEY` (and optionally `AZURE_ENDPOINT`, `AZURE_DEPLOYMENT`)
in `.env`.

## Run

```powershell
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs for the interactive Swagger UI.

## Example request

```bash
curl -X POST "http://127.0.0.1:8000/extract" \
  -H "accept: application/json" \
  -F "file=@samples/test_docs/pan.png" \
  -F "expected_name=RAHUL SHARMA"
```

## Example response

```json
{
  "success": true,
  "document_type": "pan",
  "extracted_data": {
    "document_type": "pan",
    "name": "RAHUL SHARMA",
    "dob": "12/04/1990",
    "pan_number": "ABCDE1234F",
    "aadhaar_number": null,
    "account_number": null,
    "ifsc": null,
    "bank_name": null,
    "checkboxes": [],
    "signature_present": true,
    "raw_text": "INCOME TAX DEPARTMENT ..."
  },
  "layout": { "regions": [ { "type": "header", "x": 10, "y": 5, "w": 600, "h": 60 } ] },
  "validation": {
    "aadhaar_valid": null,
    "pan_valid": true,
    "ifsc_valid": null,
    "account_valid": null,
    "name_match_score": 100.0,
    "errors": []
  },
  "confidence": 0.71
}
```

## Notes
- Strict JSON output is enforced via the prompt; the OCR service also defensively
  strips markdown fences and recovers JSON blocks.
- Layout detection is heuristic-only (OpenCV contours) — no LayoutLM.
- No auth, no DB, no queues — this is intentionally a single-process MVP.
