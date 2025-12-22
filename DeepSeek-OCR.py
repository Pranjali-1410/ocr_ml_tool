from gradio_client import Client, handle_file

client = Client("khang119966/DeepSeek-OCR-DEMO")
result = client.predict(
		image=handle_file('samples/Screenshot.png'),
		model_size="Gundam (Recommended)",
		task_type="📝 Free OCR",
		ref_text="Hello!!",
		api_name="/process_ocr_task"
)
print(result)