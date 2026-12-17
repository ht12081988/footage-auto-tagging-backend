import requests
for m in ['kamalchibrani/yolov8_fall_detection', 'skumar310/Human_action_detection_and_Tracking_with_yolov8']:
    res = requests.get(f'https://huggingface.co/api/models/{m}/tree/main').json()
    for f in res:
        if f.get('path', '').endswith('.pt'):
            print(f"https://huggingface.co/{m}/resolve/main/{f['path']}")
