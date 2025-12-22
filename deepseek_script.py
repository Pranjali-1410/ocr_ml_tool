import os
import json
import re
import tempfile
from pdf2image import convert_from_path
from PIL import Image
from gradio_client import Client, handle_file
import openpyxl


# ----------------------------
# Load Keywords
# ----------------------------
with open("keywords.json", "r", encoding="utf-8") as f:
    KEYWORDS = json.load(f)

NORMALIZED_HEADERS = list(KEYWORDS.keys())

# ----------------------------
# OCR Function (DeepSeek)
# ----------------------------
def run_deepseek_ocr(image_path):
    client = Client("khang119966/DeepSeek-OCR-DEMO")

    result = client.predict(
        image=handle_file(image_path),
        model_size="Gundam (Recommended)",
        task_type="📝 Free OCR",
        ref_text="Hello!!",
        api_name="/process_ocr_task"
    )
    return result


# ----------------------------
# Detect PDF or Image
# ----------------------------
def convert_pdf_to_images(pdf_path):
    pages = convert_from_path(pdf_path, dpi=300)
    image_paths = []

    temp_dir = tempfile.mkdtemp()

    for i, page in enumerate(pages):
        img_path = os.path.join(temp_dir, f"page_{i}.png")
        page.save(img_path, "PNG")
        image_paths.append(img_path)

    return image_paths


def prepare_input(path):
    ext = path.lower().split(".")[-1]
    
    if ext == "pdf":
        return convert_pdf_to_images(path)
    else:
        return [path]  # single image


# ----------------------------
# Extracting Fields from OCR Text
# ----------------------------
def extract_fields(text):
    extracted = {header: "none" for header in NORMALIZED_HEADERS}

    lines = text.split("\n")

    for header, synonyms in KEYWORDS.items():
        for line in lines:
            clean_line = line.lower()

            if any(keyword.lower() in clean_line for keyword in synonyms):
                match = re.findall(r"[A-Za-z0-9\-.,/ ]+", line)
                if match:
                    extracted[header] = match[-1].strip()
                break

    return extracted


# ----------------------------
# Save Results to Excel
# ----------------------------
def save_to_excel(data, output_file="extracted_data.xlsx"):
    wb = openpyxl.Workbook()
    ws = wb.active

    headers = NORMALIZED_HEADERS
    ws.append(headers)

    row = [data.get(h, "none") for h in headers]
    ws.append(row)

    wb.save(output_file)
    print(f"\n✅ Excel created: {output_file}")


# ----------------------------
# Main Pipeline
# ----------------------------
def process_document(path):
    print("\n📄 Processing:", path)

    images = prepare_input(path)
    print(f"🖼 {len(images)} page(s)/image(s) detected")

    full_text = ""

    for img in images:
        print("🔎 Running DeepSeek OCR on:", img)
        ocr_result = run_deepseek_ocr(img)

        # Many OCR models return list of blocks → convert to plain text
        full_text += "\n" + str(ocr_result)

    print("\n📝 OCR TEXT:\n", full_text[:700], "...")

    extracted = extract_fields(full_text)

    print("\n🔍 Extracted Values:")
    for k, v in extracted.items():
        print(f"{k}: {v}")

    save_to_excel(extracted)


# ----------------------------
# RUN
# ----------------------------
if __name__ == "__main__":
    file_path = "samples/Screenshot.png"   # <-- Replace with your file
    process_document(file_path)
