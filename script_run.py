"""
extract_fields.py
Uses Llama-3.2-3B-Instruct (HF Inference API)
to extract structured information from messy OCR text.
"""

import os
import json
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PersianOCR import run_persian_ocr

load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY") or os.getenv("HF_TOKEN")

client = InferenceClient(
    model="meta-llama/Llama-3.2-3B-Instruct",
    token=HF_API_KEY
)

# ---------------------------------------------
# Extraction Function
# ---------------------------------------------
def extract_fields(ocr_text: str) -> dict:

    prompt = f"""
You are an expert in extracting structured financial fields from very messy OCR text.

OCR TEXT:
-----------------------
{ocr_text}
-----------------------

Extract these fields:
- total amount
- account number
- account name
- branch code
- bank name
- vendor name
- address
- country
- zip

Rules:
- If a field is missing → return "none"
- Convert Persian digits (۰۱۲۳۴۵۶۷۸۹) → English digits
- Fix spacing errors and broken numbers ("1 2 3" → "123")
- Treat synonyms like "basic rent", "rent amount", "rental amount", "amount payable" as → total amount
- Output ONLY valid JSON.
- No explanation, no extra text.

Return JSON in this exact format:
{{
  "total_amount": "",
  "account_number": "",
  "account_name": "",
  "branch_code": "",
  "bank_name": "",
  "vendor_name": "",
  "address": "",
  "country": "",
  "zip": ""
}}
"""

    response = client.chat_completion(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=800
    )

    output = response.choices[0].message["content"]

    # Try to parse JSON
    try:
        return json.loads(output)
    except json.JSONDecodeError:
        print("⚠️ Model returned invalid JSON. Raw output:")
        print(output)
        return {}


# ---------------------------------------------
# MAIN PROCESS: OCR → Extraction
# ---------------------------------------------
if __name__ == "__main__":
    IMAGE_PATH = "samples/Screenshot.png"  # change to your file

    print("\n=== STEP 1: Running Persian OCR ===")
    ocr_text = run_persian_ocr(IMAGE_PATH)

    print("\n=== STEP 2: Extracting fields using Llama-3.2-3B ===")
    extracted = extract_fields(ocr_text)

    print("\n=== FINAL STRUCTURED OUTPUT ===")
    print(json.dumps(extracted, indent=4, ensure_ascii=False))
