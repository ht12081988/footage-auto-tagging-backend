import os

def rewrite_video_processing_globals():
    file_path = r"e:\Pro\Footage Auto Tagging\backend\video_processing.py"
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # We replace get_plate_detector
    old_plate = """_plate_detector = None

def get_plate_detector():
    global _plate_detector
    if _plate_detector is None:
        try:
            from ultralytics import YOLO
            from huggingface_hub import hf_hub_download
            # Download and cache the model from Hugging Face
            model_path = hf_hub_download(repo_id="Koushim/yolov8-license-plate-detection", filename="best.pt")
            _plate_detector = YOLO(model_path)
            print("[LPR] YOLOv8-Plate detector model loaded successfully.")
        except Exception as e:
            print(f"[LPR] Failed to load plate detector: {e}")
            _plate_detector = False
    return _plate_detector"""

    new_plate = """def _load_plate_detector():
    from ultralytics import YOLO
    from huggingface_hub import hf_hub_download
    model_path = hf_hub_download(repo_id="Koushim/yolov8-license-plate-detection", filename="best.pt")
    print("[LPR] YOLOv8-Plate detector model loaded successfully.")
    return YOLO(model_path)

def get_plate_detector():
    from model_manager import model_manager
    try:
        return model_manager.get_model("yolov8_plate", _load_plate_detector, required_vram_mb=150)
    except Exception as e:
        print(f"[LPR] Failed to load plate detector: {e}")
        return False"""
    content = content.replace(old_plate, new_plate)

    old_easyocr = """_easyocr_reader = None

def get_easyocr_reader():
    global _easyocr_reader
    if _easyocr_reader is None:
        try:
            import easyocr
            import torch
            use_gpu = torch.cuda.is_available()
            _easyocr_reader = easyocr.Reader(['en'], gpu=use_gpu)
            print(f"[LPR] EasyOCR Reader loaded successfully (GPU={use_gpu}).")
        except Exception as e:
            import traceback
            print(f"[LPR] EasyOCR initialization error: {e}\\n{traceback.format_exc()}")
            _easyocr_reader = False
    return _easyocr_reader"""

    new_easyocr = """def _load_easyocr_reader():
    import easyocr
    import torch
    use_gpu = torch.cuda.is_available()
    reader = easyocr.Reader(['en'], gpu=use_gpu)
    print(f"[LPR] EasyOCR Reader loaded successfully (GPU={use_gpu}).")
    return reader

def get_easyocr_reader():
    from model_manager import model_manager
    try:
        return model_manager.get_model("easyocr", _load_easyocr_reader, required_vram_mb=400)
    except Exception as e:
        import traceback
        print(f"[LPR] EasyOCR initialization error: {e}\\n{traceback.format_exc()}")
        return False"""
    content = content.replace(old_easyocr, new_easyocr)

    old_pose = """_pose_session = None

def get_pose_session():
    global _pose_session
    if _pose_session is None:
        try:
            import onnxruntime as ort
            model_path = os.path.join(os.path.dirname(__file__), "rtmpose-wholebody.onnx")
            if not os.path.exists(model_path):
                print(f"[Pose] Model not found at {model_path}. Please download it.")
                _pose_session = False
            else:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                _pose_session = ort.InferenceSession(model_path, providers=providers)
                print(f"[Pose] RTMPose-Wholebody ONNX loaded successfully. Providers: {_pose_session.get_providers()}")
        except Exception as e:
            print(f"[Pose] ONNX initialization error: {e}")
            _pose_session = False
    return _pose_session"""

    new_pose = """def _load_pose_session():
    import onnxruntime as ort
    model_path = os.path.join(os.path.dirname(__file__), "rtmpose-wholebody.onnx")
    if not os.path.exists(model_path):
        print(f"[Pose] Model not found at {model_path}. Please download it.")
        raise Exception("Pose Model not found.")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)
    print(f"[Pose] RTMPose-Wholebody ONNX loaded successfully. Providers: {session.get_providers()}")
    return session

def get_pose_session():
    from model_manager import model_manager
    try:
        return model_manager.get_model("rtmpose", _load_pose_session, required_vram_mb=200)
    except Exception as e:
        print(f"[Pose] ONNX initialization error: {e}")
        return False"""
    content = content.replace(old_pose, new_pose)

    old_action = """_action_session = None

def get_action_session():
    global _action_session
    if _action_session is None:
        try:
            import onnxruntime as ort
            model_path = os.path.join(os.path.dirname(__file__), "ctrgcn_ntu120.onnx")
            if not os.path.exists(model_path):
                print(f"[Action] Model not found at {model_path}.")
                _action_session = False
            else:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                _action_session = ort.InferenceSession(model_path, providers=providers)
                print(f"[Action] CTR-GCN ONNX loaded. Providers: {_action_session.get_providers()}")
        except Exception as e:
            print(f"[Action] ONNX initialization error: {e}")
            _action_session = False
    return _action_session"""

    new_action = """def _load_action_session():
    import onnxruntime as ort
    model_path = os.path.join(os.path.dirname(__file__), "ctrgcn_ntu120.onnx")
    if not os.path.exists(model_path):
        print(f"[Action] Model not found at {model_path}.")
        raise Exception("Action Model not found.")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    session = ort.InferenceSession(model_path, providers=providers)
    print(f"[Action] CTR-GCN ONNX loaded. Providers: {session.get_providers()}")
    return session

def get_action_session():
    from model_manager import model_manager
    try:
        return model_manager.get_model("ctrgcn", _load_action_session, required_vram_mb=100)
    except Exception as e:
        print(f"[Action] ONNX initialization error: {e}")
        return False"""
    content = content.replace(old_action, new_action)
    
    with open("rewrite_temp_vid.py", "w", encoding="utf-8") as f:
        f.write(content)

if __name__ == '__main__':
    rewrite_video_processing_globals()
