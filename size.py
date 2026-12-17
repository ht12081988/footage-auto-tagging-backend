import requests
models = ["siwon23/violence-detection-yolov8", "Notacodinggeek/yolov8n-blood-violence", "kamalchibrani/yolov8_fall_detection"]
for m in models:
    res = requests.get(f"https://huggingface.co/api/models/{m}/tree/main").json()
    for f in res:
        if f.get("path", "").endswith(".pt"):
            print(f"{m} - {f['path']}: {f.get('size', 0) / 1024 / 1024:.2f} MB")
