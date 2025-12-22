# import os
# import base64
# import requests
# from dotenv import load_dotenv
# from gradio_client import Client, handle_file


# # Load API key
# load_dotenv()
# API_KEY = os.getenv("HF_TOKEN")

# HEADERS = {"Authorization": f"Bearer {API_KEY}"}


# def read_image_as_base64(path):
#     with open(path, "rb") as f:
#         return base64.b64encode(f.read()).decode("utf-8")


# # def test_ocr_model(model, image_path):
# #     # NEW ENDPOINT — required by Hugging Face
# #     url = f"https://router.huggingface.co/{model}/__call__"

# #     image_base64 = read_image_as_base64(image_path)
# #     payload = {"inputs": image_base64}

# #     print(f"\n🔹 Testing Model: {model}")
# #     response = requests.post(url, headers=HEADERS, json=payload)

# #     print("Status:", response.status_code)
# #     try:
# #         print("Output:", response.json())
# #     except Exception:
# #         print("Raw output:", response.text)


# # -------------------------
# # CHANGE MODEL OR IMAGE HERE
# # # -------------------------

# # MODEL_NAME = "AlirezaF138/Persian-OCR"
# # IMAGE_PATH = "samples/Screenshot.png"

# # test_ocr_model(MODEL_NAME, IMAGE_PATH)


# client = Client("AlirezaF138/Persian-OCR")
# result = client.predict(
# 		input_type="Image",
# 		file=handle_file('samples/Screenshot 2025-11-25 at 15.13.06.png'),
# 		lang="eng",
# 		api_name="/predict"
# )
# print("here it is: ",result)

"""
persian_ocr.py
Runs OCR using Persian-OCR model (or any other Gradio model).
Returns OCR text ONLY. No extraction logic here.
"""

import os
from dotenv import load_dotenv
from gradio_client import Client, handle_file

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")


def run_persian_ocr(image_path: str) -> str:
    """
    Runs Persian OCR on an image and returns OCR text as a string.
    """

    print(f"\n🔹 Running Persian OCR on: {image_path}")

    client = Client("AlirezaF138/Persian-OCR", HF_TOKEN)

    result = client.predict(
        input_type="Image",
        file=handle_file(image_path),
        lang="eng",            # change to 'fas' if supported
        api_name="/predict"
    )

    print("\n📌 OCR RAW RESULT:")
    print(result)

    # Convert whatever is returned into plain text
    return str(result)


if __name__ == "__main__":
    # Example usage
    IMAGE_PATH = "samples/Screenshot.png"
    ocr_text = run_persian_ocr(IMAGE_PATH)
    print("\nFinal OCR text:\n", ocr_text)
