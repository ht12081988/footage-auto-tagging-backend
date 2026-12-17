import requests
for query in ['smoking yolov8', 'weapon yolov8', 'gun yolov8', 'yolov8 behavior']:
    url = f"https://huggingface.co/api/models?search={query}"
    res = requests.get(url).json()
    if isinstance(res, list):
        for m in res[:2]:
            repo = m['id']
            try:
                files = requests.get(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=True").json()
                if isinstance(files, list):
                    for f in files:
                        if f.get('path', '').endswith('.pt'):
                            print(f"FOUND: https://huggingface.co/{repo}/resolve/main/{f['path']}")
                            break
            except Exception as e:
                pass
