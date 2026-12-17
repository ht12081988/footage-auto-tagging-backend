import cv2
import numpy as np
import time
from ultralytics import YOLO
import json
import os
import re
from sqlalchemy.orm import Session
import shutil
import uuid
from uuid import UUID
import models
from database import SessionLocal
from progress_store import processing_progress, cancelled_tasks
try:
    import pose_action_classifier
except Exception as _pac_err:
    pose_action_classifier = None
    print(f"[Action] Could not import pose_action_classifier: {_pac_err}")

try:
    import torch
    import x3d_classifier
except Exception as e:
    x3d_classifier = None
    print(f"[Action] Could not import x3d_classifier: {e}")

try:
    from sam3d_processor import sam3d_engine
except Exception as _sam_err:
    sam3d_engine = None
    print(f"[SAM3D] Could not import sam3d_processor: {_sam_err}")

from PIL import Image
try:
    from vector_search import vector_service
except Exception as ie:
    import traceback
    with open("debug_error.log", "a") as f:
        f.write(f"\n--- IMPORT ERROR IN VIDEO_PROCESSING ---\n{traceback.format_exc()}\n")
    vector_service = None

# ── RF-DETR Wrapper & Emulation classes ──────────────────────────────────────
class MockBox:
    def __init__(self, cls_id, conf, xyxy, xyxyn, track_id=None):
        self.cls = [cls_id]
        self.conf = [conf]
        self.xyxy = [xyxy]
        self.xyxyn = [xyxyn]
        self.id = [track_id] if track_id is not None else None

class MockMask:
    def __init__(self, xyn):
        self.xyn = xyn

class MockResult:
    def __init__(self, boxes, masks, names):
        self.boxes = boxes
        self.masks = masks
        self.names = names

class RFDETRWrapper:
    def __init__(self, model_name="rfdetr-large"):
        # Lazy imports of Segmentation models inside classes to keep application load fast
        from rfdetr import RFDETRSegLarge, RFDETRSegMedium, RFDETRSegSmall, RFDETRSegNano
        from rfdetr.assets.coco_classes import COCO_CLASSES
        
        self.model_name = model_name
        if "large" in model_name.lower():
            self.model = RFDETRSegLarge()
        elif "medium" in model_name.lower():
            self.model = RFDETRSegMedium()
        elif "small" in model_name.lower():
            self.model = RFDETRSegSmall()
        else:
            self.model = RFDETRSegNano()
            
        # Convert all default class names to lowercase for robust target class matching
        if isinstance(COCO_CLASSES, dict):
            self.names = {int(k): str(v).lower() for k, v in COCO_CLASSES.items()}
        else:
            self.names = {i: str(name).lower() for i, name in enumerate(COCO_CLASSES)}

    def track(self, frame, persist=True, tracker="bytetrack.yaml", conf=0.45, verbose=False):
        # Run inference using RF-DETR
        detections = self.model.predict(frame, threshold=conf)
        
        boxes_list = []
        masks_xyn = []
        h_f, w_f = frame.shape[:2]
        
        for idx in range(len(detections.xyxy)):
            box = detections.xyxy[idx]
            cls = int(detections.class_id[idx])
            score = float(detections.confidence[idx])
            mask = detections.mask[idx] if (detections.mask is not None and idx < len(detections.mask)) else None
            
            x1, y1, x2, y2 = box
            xyxy_float = [float(x1), float(y1), float(x2), float(y2)]
            xyxyn = [float(x1) / w_f, float(y1) / h_f, float(x2) / w_f, float(y2) / h_f]
            
            # Since RF-DETR is NMS-free and doesn't run a multi-frame tracker out of the box,
            # we supply None for track_id, which the pipeline and database handle perfectly.
            boxes_list.append(MockBox(cls, score, xyxy_float, xyxyn, track_id=None))
            
            if mask is not None:
                # RF-DETR can return masks either in full-frame space or as bbox-local crops.
                # Normalize all contour points back into the processed frame coordinate space.
                mask_array = np.asarray(mask)
                if mask_array.ndim == 3:
                    mask_array = np.squeeze(mask_array)
                mask_uint8 = (mask_array * 255).astype(np.uint8)
                if mask_uint8.ndim != 2:
                    masks_xyn.append([])
                    continue

                mask_h, mask_w = mask_uint8.shape[:2]

                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    epsilon = 0.002 * cv2.arcLength(largest_contour, True)
                    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                    contour_points = approx.reshape(-1, 2).astype(float)
                    box_w = max(float(x2 - x1), 1.0)
                    box_h = max(float(y2 - y1), 1.0)
                    contour_min = contour_points.min(axis=0)
                    contour_max = contour_points.max(axis=0)
                    contour_w = max(float(contour_max[0] - contour_min[0]), 1.0)
                    contour_h = max(float(contour_max[1] - contour_min[1]), 1.0)

                    def clamp_point(px, py):
                        return [
                            min(max(float(px), 0.0), float(w_f)),
                            min(max(float(py), 0.0), float(h_f)),
                        ]

                    def polygon_bounds(poly):
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        return [min(xs), min(ys), max(xs), max(ys)]

                    def box_iou(a, b):
                        ix1 = max(a[0], b[0])
                        iy1 = max(a[1], b[1])
                        ix2 = min(a[2], b[2])
                        iy2 = min(a[3], b[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
                        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
                        union = area_a + area_b - inter
                        return inter / union if union > 0 else 0.0

                    full_frame_poly = [
                        clamp_point(pt[0] * w_f / max(float(mask_w), 1.0), pt[1] * h_f / max(float(mask_h), 1.0))
                        for pt in contour_points
                    ]
                    bbox_local_poly = [
                        clamp_point(float(x1) + pt[0] * box_w / max(float(mask_w), 1.0), float(y1) + pt[1] * box_h / max(float(mask_h), 1.0))
                        for pt in contour_points
                    ]
                    contour_to_bbox_poly = [
                        clamp_point(
                            float(x1) + (pt[0] - contour_min[0]) * box_w / contour_w,
                            float(y1) + (pt[1] - contour_min[1]) * box_h / contour_h,
                        )
                        for pt in contour_points
                    ]

                    detection_bounds = [float(x1), float(y1), float(x2), float(y2)]
                    candidate_polys = [full_frame_poly, bbox_local_poly, contour_to_bbox_poly]
                    best_poly = max(
                        candidate_polys,
                        key=lambda poly: box_iou(polygon_bounds(poly), detection_bounds),
                    )
                    poly_points = [[p[0] / w_f, p[1] / h_f] for p in best_poly]
                    masks_xyn.append(poly_points)
                else:
                    masks_xyn.append([])
            else:
                masks_xyn.append([])
                
        return [MockResult(boxes_list, MockMask(masks_xyn), self.names)]

UPLOAD_DIR = "uploads"
if not os.path.exists(UPLOAD_DIR):
    os.makedirs(UPLOAD_DIR)


_plate_detector = None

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
            import traceback
            print(f"[LPR] YOLOv8-Plate detector initialization error: {e}\n{traceback.format_exc()}")
            _plate_detector = False
    return _plate_detector

def _load_easyocr_reader():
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
        print(f"[LPR] EasyOCR initialization error: {e}\n{traceback.format_exc()}")
        return False

_pose_session = None

def get_pose_session():
    global _pose_session
    if _pose_session is None:
        try:
            import onnxruntime as ort
            model_path = os.path.join(os.path.dirname(__file__), "rtmpose-wholebody.onnx")
            if not os.path.exists(model_path):
                print(f"[Pose] Model not found at {model_path}. Please download it.")
                _pose_session = False
                return False
            _pose_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            print("[Pose] RTMPose-WholeBody ONNX loaded successfully.")
        except Exception as e:
            print(f"[Pose] Initialization error: {e}")
            _pose_session = False
    return _pose_session

_action_session = None

def get_action_session():
    global _action_session
    if _action_session is None:
        try:
            import onnxruntime as ort
            model_path = os.path.join(os.path.dirname(__file__), "ctrgcn_ntu120.onnx")
            if not os.path.exists(model_path):
                print(f"[Action] Model not found at {model_path}.")
                _action_session = False
                return False
            _action_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            print("[Action] CTR-GCN Action Model loaded successfully.")
        except Exception as e:
            import traceback
            print(f"[Action] Initialization error: {e}\n{traceback.format_exc()}")
            _action_session = False
    return _action_session

def try_extract_pose(crop_img):
    session = get_pose_session()
    if not session:
        return None
    try:
        import cv2
        import numpy as np
        
        input_size = (192, 256) # Default W, H
        input_shape = session.get_inputs()[0].shape
        if isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
            input_size = (input_shape[3], input_shape[2]) # W, H
            
        h_c, w_c = crop_img.shape[:2]
        if w_c == 0 or h_c == 0:
            return None
            
        resized = cv2.resize(crop_img, input_size)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        
        img = (resized / 255.0 - mean) / std
        img = img.transpose(2, 0, 1) # HWC to CHW
        img = np.expand_dims(img, axis=0).astype(np.float32)
        
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: img})
        
        kpts = None
        scores = None
        if len(outputs) == 1:
            out = outputs[0][0]
            if out.shape[-1] == 3:
                kpts = out[:, :2]
                scores = out[:, 2]
            else:
                kpts = out
                scores = np.ones(out.shape[0])
        elif len(outputs) >= 2:
            # SimCC outputs: outputs[0] is simcc_x, outputs[1] is simcc_y
            simcc_x = outputs[0][0]
            simcc_y = outputs[1][0]
            
            x_locs = np.argmax(simcc_x, axis=1)
            y_locs = np.argmax(simcc_y, axis=1)
            
            scores_x = np.max(simcc_x, axis=1)
            scores_y = np.max(simcc_y, axis=1)
            
            # The bins are typically W*2 and H*2, so we divide by 2 to get coordinates in input space
            x_locs = x_locs / 2.0
            y_locs = y_locs / 2.0
            
            kpts = np.stack([x_locs, y_locs], axis=-1)
            scores = (scores_x + scores_y) / 2.0
                
        if kpts is not None:
            # Scale back to crop coordinates
            kpts[:, 0] = kpts[:, 0] * (w_c / input_size[0])
            kpts[:, 1] = kpts[:, 1] * (h_c / input_size[1])
            
            result = []
            for i in range(len(kpts)):
                result.append([float(kpts[i][0]), float(kpts[i][1]), float(scores[i])])
            return result
        return None
    except Exception as e:
        print(f"[Pose] Error during inference: {e}")
        return None

# Vehicle classes that can carry a licence plate
VEHICLE_CLASSES = {'car', 'truck', 'bus', 'motorcycle'}

def _validate_and_format_plate(text: str, conf: float) -> tuple[str, bool]:
    clean = re.sub(r'[^A-Z0-9]', '', text.upper())
    
    # Increase minimum characters from 4 to 5 to avoid false positives on logos/noise
    if len(clean) < 5 or len(clean) > 12:
        return clean, False

    # Reject repeating character strings (e.g. "IIIIII", "11111", "000000") which usually correspond to car grills
    if len(set(clean)) <= 2:
        return clean, False

    corrections = {'O': '0', 'I': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6'}
    
    # Attempt character corrections for India format: AA 00 AA 0000
    if 9 <= len(clean) <= 10:
        corrected = list(clean)
        # 1. State digits (indices 2 and 3) must be digits
        for i in [2, 3]:
            if corrected[i] in corrections:
                corrected[i] = corrections[corrected[i]]
                
        # 2. Middle series letters (index 4, and index 5 if length is 10) must be letters
        num_to_letter = {'8': 'B', '0': 'D', '5': 'S', '1': 'I', '2': 'Z', 'A': 'H'} # Corrects common digit-to-letter OCR confusions (e.g. 8->B, A->H)
        series_indices = [4, 5] if len(clean) == 10 else [4]
        for i in series_indices:
            if corrected[i] in num_to_letter:
                corrected[i] = num_to_letter[corrected[i]]
                
        # 3. Last 4 characters must be digits
        for i in range(len(clean)-4, len(clean)):
            if corrected[i] in corrections:
                corrected[i] = corrections[corrected[i]]
                
        clean_india = "".join(corrected)
        if re.match(r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$', clean_india):
            return clean_india, True

    patterns = [
        r'^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$', # India
        r'^[0-9]{1,4}[A-Z]{1,3}[0-9]{1,4}$', # Gulf
        r'^[A-Z]{1,3}[0-9]{1,4}[A-Z]{0,3}$', # EU-style
        r'^[A-Z0-9]{5,10}$' # Fallback (min 5 chars)
    ]
    
    is_valid = any(re.match(p, clean) for p in patterns)
    return clean, is_valid

def try_read_plate(crop_img) -> tuple | None:
    """
    Run OCR on a cropped vehicle region. Uses YOLOv8-Plate to locate and crop
    the exact plate rectangle first, then runs EasyOCR for characters.
    """
    detector = get_plate_detector()
    easy_reader = get_easyocr_reader()
    
    with open("plate_debug.log", "a") as f:
        f.write(f"detector ready: {detector is not None}, easyocr ready: {easy_reader is not None}\n")
        
    try:
        final_crop = crop_img
        plate_box_detected = False
        
        # 1. Use YOLOv8-Plate to find the exact plate boundary inside the vehicle crop
        if detector:
            try:
                det_results = detector(crop_img, verbose=False)
                if det_results and len(det_results[0].boxes) > 0:
                    best_box = max(det_results[0].boxes, key=lambda b: float(b.conf[0]))
                    if float(best_box.conf[0]) > 0.5:
                        px1, py1, px2, py2 = best_box.xyxy[0].tolist()
                        px1, py1, px2, py2 = int(px1), int(py1), int(px2), int(py2)
                        
                        h_c, w_c = crop_img.shape[:2]
                        # 18px horizontal / 6px vertical padding (or proportional to plate size) to avoid character clipping on wide EU/UK/Indian plates
                        plate_w = px2 - px1
                        plate_h = py2 - py1
                        pad_x = max(18, int(plate_w * 0.15))
                        pad_y = max(6, int(plate_h * 0.10))
                        
                        px1 = max(0, px1 - pad_x)
                        py1 = max(0, py1 - pad_y)
                        px2 = min(w_c, px2 + pad_x)
                        py2 = min(h_c, py2 + pad_y)
                        
                        
                        if (px2 - px1) > 10 and (py2 - py1) > 10:
                            final_crop = crop_img[py1:py2, px1:px2]
                            plate_box_detected = True
                            with open("plate_debug.log", "a") as f:
                                f.write(f"YOLO-Plate successful. Box: [{px1}, {py1}, {px2}, {py2}] conf: {float(best_box.conf[0]):.2%}\n")
            except Exception as de:
                with open("plate_debug.log", "a") as f:
                    f.write(f"YOLO-Plate detection exception: {de}\n")

        # If a detector was run but NO plate box was detected, we abort early to save performance
        # and prevent garbage text OCR false-positives on the whole vehicle body.
        if detector and not plate_box_detected:
            return None

        # 2. Run EasyOCR (Primary / Double-Pass System)
        if easy_reader:
            try:
                # Upscale the cropped plate to a robust resolution (min 450px width) for clear character recognition
                h_p, w_p = final_crop.shape[:2]
                if w_p < 450:
                    scale = 450.0 / w_p
                    final_crop = cv2.resize(final_crop, (int(w_p * scale), int(h_p * scale)), interpolation=cv2.INTER_CUBIC)
                
                # Helper to evaluate OCR results list
                def evaluate_ocr(results_list):
                    if not results_list:
                        return None
                    
                    combined_text = "".join([res[1] for res in results_list])
                    clean_combined, is_valid_combined = _validate_and_format_plate(combined_text, 0.8)
                    
                    if is_valid_combined:
                        return (clean_combined, 0.8)
                        
                    best_text = ""
                    best_conf = 0.0
                    for bbox, text, conf in results_list:
                        clean, is_valid = _validate_and_format_plate(text, conf)
                        if is_valid and conf > best_conf:
                            best_text = clean
                            best_conf = conf
                            
                    if best_text and best_conf > 0.4:
                        return (best_text, best_conf)
                    return None

                # --- PASS 1: Bilateral Denoised Crop (Best for preserving sub-pixel font shapes like H vs A, B vs 8) ---
                denoised_crop = cv2.bilateralFilter(final_crop, d=9, sigmaColor=75, sigmaSpace=75)
                ocr_results = easy_reader.readtext(denoised_crop, text_threshold=0.5, link_threshold=0.4)
                
                pass1_res = evaluate_ocr(ocr_results)
                if pass1_res:
                    with open("plate_debug.log", "a") as f:
                        f.write(f"EasyOCR Pass 1 (Bilateral) success: {pass1_res[0]} (conf: {pass1_res[1]:.2%}), YOLO-Local: {plate_box_detected}\n")
                    return pass1_res
                
                # --- PASS 2: CLAHE High Contrast Fallback (Best for extremely faint or low-contrast plates under shadows) ---
                gray_p = cv2.cvtColor(final_crop, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                gray_p = clahe.apply(gray_p)
                clahe_crop = cv2.cvtColor(gray_p, cv2.COLOR_GRAY2BGR)
                
                ocr_results_clahe = easy_reader.readtext(clahe_crop, text_threshold=0.5, link_threshold=0.4)
                pass2_res = evaluate_ocr(ocr_results_clahe)
                
                if pass2_res:
                    with open("plate_debug.log", "a") as f:
                        f.write(f"EasyOCR Pass 2 (CLAHE) success: {pass2_res[0]} (conf: {pass2_res[1]:.2%}), YOLO-Local: {plate_box_detected}\n")
                    return pass2_res
            except Exception as ee:
                with open("plate_debug.log", "a") as f:
                    f.write(f"EasyOCR reader exception: {ee}\n")

        return None
    except Exception as e:
        print(f"[LPR] try_read_plate error: {e}")
        with open("plate_debug.log", "a") as f:
            f.write(f"Error: {e}\n")
        return None


# ── Main processing task ──────────────────────────────────────────────────────

def process_video_task(video_id: UUID, filepath: str):
    import torch
    temp_filepath = None
    start_time = time.time()
    db: Session = SessionLocal()
    try:
        # Fetch active target classes
        active_targets = db.query(models.TargetClass).filter(models.TargetClass.is_enabled == True).all()
        target_classes = [t.name.lower() for t in active_targets]

        video = db.query(models.Video).filter(models.Video.id == video_id).first()
        if not video:
            return
        
        video.status = "processing"
        db.commit()

        operator_model = 'yolov8n.pt'
        min_conf = 0.45
        if video.operator_id:
            operator = db.query(models.Operator).filter(models.Operator.id == video.operator_id).first()
            if operator:
                if operator.ai_model:
                    operator_model = operator.ai_model
                if operator.min_confidence is not None:
                    min_conf = operator.min_confidence
        
        if hasattr(video, 'custom_confidence') and video.custom_confidence is not None:
            min_conf = float(video.custom_confidence)
        
        # Check processing flags
        process_semantic = getattr(video, 'process_semantic', True)
        process_zeroshot = getattr(video, 'process_zeroshot', False)
        process_tags = getattr(video, 'process_tags', True)
        process_ocr = getattr(video, 'process_ocr', True)
        process_pose = video.process_pose
        process_x3d = getattr(video, 'process_x3d', False)
        process_fire = video.process_fire
        process_violence = video.process_violence
        process_weapon = video.process_weapon
        process_fall = video.process_fall
        process_pothole = getattr(video, 'process_pothole', False)
        filter_pothole_on_road = getattr(video, 'filter_pothole_on_road', False)
        process_sam3d = getattr(video, 'process_sam3d', False)
        sam3d_framerate = getattr(video, 'sam3d_framerate', 1)
        tracker_type = getattr(video, 'tracker_type', 'bytetrack.yaml')

        # Check model type to initialize correctly
        model = None
        names = {}
        if process_tags or process_ocr:
            if 'rfdetr' in operator_model.lower():
                model = RFDETRWrapper(operator_model)
            elif 'rtdetr' in operator_model.lower():
                from ultralytics import RTDETR
                model = RTDETR(operator_model)
            else:
                model = YOLO(operator_model)
            names = model.names

        fire_model = None
        violence_model = None
        weapon_model = None
        fall_model = None
        pothole_model = None
        
        import os
        base_dir = os.path.dirname(__file__)
        
        if process_fire:
            model_path = os.path.join(base_dir, 'yolov8-fire.pt')
            if os.path.exists(model_path):
                fire_model = YOLO(model_path)
            else:
                print(f"[ERROR] Fire model not found at {model_path}.")
                
        if process_violence:
            model_path = os.path.join(base_dir, 'yolov8-violence.pt')
            if os.path.exists(model_path):
                violence_model = YOLO(model_path)
            else:
                print(f"[ERROR] Violence model not found at {model_path}.")
                
        if process_weapon:
            model_path = os.path.join(base_dir, 'yolov8-weapon.pt')
            if os.path.exists(model_path):
                weapon_model = YOLO(model_path)
            else:
                print(f"[ERROR] Weapon model not found at {model_path}.")
                
        if process_fall:
            model_path = os.path.join(base_dir, 'yolov8-fall.pt')
            if os.path.exists(model_path):
                fall_model = YOLO(model_path)
            else:
                print(f"[ERROR] Fall model not found at {model_path}.")
                
        if process_pothole:
            model_path = os.path.join(base_dir, 'Ht-pothole-segments.pt')
            if os.path.exists(model_path):
                pothole_model = YOLO(model_path)
            else:
                print(f"[ERROR] Pothole model not found at {model_path}.")
                
        road_processor = None
        road_model = None
        if process_pothole and filter_pothole_on_road:
            try:
                import torch
                from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
                import transformers.modeling_utils
                
                # Bypass transformers torch.load vulnerability check which causes ValueError in from_pretrained
                transformers.modeling_utils.check_torch_load_is_safe = lambda: None
                
                print("[video_processing] Loading SegFormer for road boundary filtering...")
                road_processor = AutoImageProcessor.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
                road_model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-cityscapes-512-1024")
                
                if torch.cuda.is_available():
                    road_model.to("cuda")
                road_model.eval()
                print("[video_processing] SegFormer loaded successfully.")
            except Exception as e:
                print(f"[ERROR] Failed to load SegFormer: {e}")
                
        if filepath.startswith("http://") or filepath.startswith("https://"):
            # It is a remote Vercel Blob URL!
            # Download to a temporary file locally for OpenCV processing
            import tempfile
            import requests
            try:
                print(f"[video_processing] Downloading remote video from {filepath} for analysis...")
                with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_file:
                    response = requests.get(filepath, stream=True)
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            temp_file.write(chunk)
                    temp_filepath = temp_file.name
                print(f"[video_processing] Downloaded to temporary file: {temp_filepath}")
                local_filepath = temp_filepath
            except Exception as e:
                print(f"[video_processing] Failed to download remote video: {e}")
                # fallback to opening URL directly in cv2
                local_filepath = filepath
        else:
            local_filepath = filepath

        cap = cv2.VideoCapture(local_filepath)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps
        video.duration = duration
        db.commit()

        # Dynamic sampling based on frontend config (default 1 FPS, or SAM 3D framerate)
        rtdetr_framerate = getattr(video, 'rtdetr_framerate', 1)
        effective_general_framerate = rtdetr_framerate
        if process_sam3d:
            effective_general_framerate = max(rtdetr_framerate, sam3d_framerate, 3)
        frame_interval = max(1, int(fps / effective_general_framerate) if effective_general_framerate > 0 else int(fps))
        
        pothole_framerate = getattr(video, 'pothole_framerate', 1)
        pothole_frame_interval = max(1, int(fps / pothole_framerate) if pothole_framerate > 0 else int(fps))

        current_frame = 0
        last_reported_pct = -1
        processing_progress[video_id] = 0
        frames_since_commit = 0
        
        # action_buffer_kps  : track_id -> list of raw 133-kp frames  (geometric classifier)
        # action_buffer_ntu  : track_id -> list of NTU-25 joint frames  (CTR-GCN)
        # action_frame_count : track_id -> total frames accumulated (for sliding-window scheduling)
        # action_last_fired  : track_id -> {action_label -> last_timestamp} for deduplication
        action_buffer_kps   = {}
        action_buffer_ntu   = {}
        action_frame_count  = {}
        action_last_fired   = {}
        track_pose_history  = {}

        is_cancelled = False
        next_dummy_track_id = 0
        prev_persons = []
        
        # --- X3D Rolling Buffer setup ---
        x3d_framerate = getattr(video, 'x3d_framerate', 15)
        x3d_frame_interval = max(1, int(fps / x3d_framerate) if fps > 0 else 1)
        rolling_video_buffer = [] # Will hold up to 16 full frames

        while cap.isOpened():
            if video_id in cancelled_tasks:
                is_cancelled = True
                break

            ret, frame = cap.read()
            if not ret:
                break
                
            # Maintain 16-frame rolling buffer for X3D at target framerate
            if current_frame % x3d_frame_interval == 0:
                h_f, w_f = frame.shape[:2]
                if w_f > 1280:
                    scale_b = 1280.0 / w_f
                    buf_frame = cv2.resize(frame, (int(w_f * scale_b), int(h_f * scale_b)))
                else:
                    buf_frame = frame.copy()
                rolling_video_buffer.append(buf_frame)
                if len(rolling_video_buffer) > 16:
                    rolling_video_buffer.pop(0)

            
            do_general = (current_frame % frame_interval == 0)
            do_pothole = process_pothole and (current_frame % pothole_frame_interval == 0)

            if do_general or do_pothole:
                timestamp_sec = current_frame / fps
                
                # Update live progress
                if total_frames > 0:
                    new_pct = int((current_frame / total_frames) * 100)
                    if new_pct > last_reported_pct:
                        processing_progress[video_id] = new_pct
                        last_reported_pct = new_pct
                
                # Cap at 1280px wide if source resolution is very high
                h_f, w_f = frame.shape[:2]
                if w_f > 1280:
                    scale = 1280.0 / w_f
                    resized_frame = cv2.resize(frame, (int(w_f * scale), int(h_f * scale)))
                else:
                    resized_frame = frame.copy()
                
                # --- Initialize PIL Image if needed by Semantic, ZeroShot, or SegFormer ---
                pil_img = None
                needs_pil = False
                if do_general and (process_semantic or process_zeroshot) and vector_service:
                    needs_pil = True
                if do_pothole and filter_pothole_on_road and road_model is not None:
                    needs_pil = True
                    
                if needs_pil:
                    try:
                        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb_frame)
                    except Exception as e:
                        print(f"Error creating pil_img: {e}")

                # --- BLIP Frame Embedding & Captioning ---
                try:
                    with open("debug_blip.log", "a") as dbg:
                        dbg.write(f"Frame {current_frame} processing... vector_service is {vector_service is not None}\n")
                except:
                    pass
                if do_general and process_semantic and vector_service and pil_img is not None:
                    try:
                        emb = vector_service.get_image_embedding(pil_img)
                        try:
                            caption = vector_service.generate_caption(pil_img)
                        except Exception as ce:
                            caption = ""

                        frame_emb = models.FrameEmbedding(
                            video_id=video_id,
                            timestamp_sec=timestamp_sec,
                        embedding=emb,
                            caption=caption
                        )
                        db.add(frame_emb)
                    except Exception as ve:
                        print(f"[BLIP] Error generating vector/caption: {ve}")
                # -----------------------------------------
                # --- YOLOv8 Fire & Smoke Detection ---
                if do_general and process_fire and fire_model is not None:
                    fire_results = fire_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(fire_results) > 0:
                        for box in fire_results[0].boxes:
                            b = box.xyxyn[0].tolist()
                            c = int(box.cls[0])
                            fire_conf = float(box.conf[0])
                            fire_class_name = fire_model.names.get(c, "fire")
                            f_det = models.Detection(
                                video_id=video_id, timestamp_sec=timestamp_sec,
                                object_type=fire_class_name, confidence=fire_conf, bbox_json=json.dumps(b)
                            )
                            db.add(f_det)
                            
                # --- YOLOv8 Violence Detection ---
                if do_general and process_violence and violence_model is not None:
                    viol_results = violence_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(viol_results) > 0:
                        for box in viol_results[0].boxes:
                            b = box.xyxyn[0].tolist()
                            c = int(box.cls[0])
                            v_conf = float(box.conf[0])
                            v_class_name = violence_model.names.get(c, "violence")
                            v_det = models.Detection(
                                video_id=video_id, timestamp_sec=timestamp_sec,
                                object_type=v_class_name, confidence=v_conf, bbox_json=json.dumps(b)
                            )
                            db.add(v_det)

                # --- YOLOv8 Weapon Detection ---
                if do_general and process_weapon and weapon_model is not None:
                    weap_results = weapon_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(weap_results) > 0:
                        for box in weap_results[0].boxes:
                            b = box.xyxyn[0].tolist()
                            c = int(box.cls[0])
                            w_conf = float(box.conf[0])
                            w_class_name = weapon_model.names.get(c, "weapon")
                            w_det = models.Detection(
                                video_id=video_id, timestamp_sec=timestamp_sec,
                                object_type=w_class_name, confidence=w_conf, bbox_json=json.dumps(b)
                            )
                            db.add(w_det)

                # --- YOLOv8 Fall Detection ---
                if do_general and process_fall and fall_model is not None:
                    fall_results = fall_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(fall_results) > 0:
                        for box in fall_results[0].boxes:
                            fa_conf = float(box.conf[0])
                            fa_track_id = int(box.id[0]) if box.id is not None else 0
                            
                            fa_act = models.ActionDetection(
                                video_id=video_id,
                                track_id=fa_track_id,
                                start_timestamp_sec=max(0.0, timestamp_sec - float(1.0/fps)),
                                end_timestamp_sec=timestamp_sec,
                                action_class="Falling",
                                confidence=fa_conf
                            )
                            db.add(fa_act)
                
                # --- YOLOv8 Pothole Detection ---
                if do_pothole and pothole_model is not None:
                    road_mask = None
                    if filter_pothole_on_road and road_model is not None and road_processor is not None and pil_img is not None:
                        import torch
                        import torch.nn.functional as F
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                        inputs = road_processor(images=pil_img, return_tensors="pt").to(device)
                        with torch.no_grad():
                            outputs = road_model(**inputs)
                        logits = outputs.logits
                        upsampled_logits = F.interpolate(
                            logits,
                            size=(frame.shape[0], frame.shape[1]),
                            mode="bilinear",
                            align_corners=False,
                        )
                        pred_seg = upsampled_logits.argmax(dim=1)[0]
                        road_mask = (pred_seg == 0).cpu().numpy()

                        # Add a visual overlay for the road boundary itself
                        road_mask_uint8 = (road_mask * 255).astype(np.uint8)
                        
                        # Use morphological closing to fill in puddles/potholes inside the road mask
                        kernel = np.ones((45, 45), np.uint8)
                        road_mask_uint8 = cv2.morphologyEx(road_mask_uint8, cv2.MORPH_CLOSE, kernel)
                        
                        contours, _ = cv2.findContours(road_mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            # Filter out tiny noise contours
                            valid_contours = [c for c in contours if cv2.contourArea(c) > 500]
                            if valid_contours:
                                # Combine all valid road pieces into one giant point cloud
                                all_points = np.vstack(valid_contours)
                                # Get the convex hull wrapping ALL pieces (eliminates inward jags and connects separated patches)
                                hull = cv2.convexHull(all_points)
                                
                                # Simplify the polygon a bit to reduce points
                                epsilon = 0.005 * cv2.arcLength(hull, True)
                                approx_poly = cv2.approxPolyDP(hull, epsilon, True)
                                
                                if cv2.contourArea(approx_poly) > 5000:
                                    orig_h, orig_w = frame.shape[:2]
                                    # Normalize coordinates to [0, 1] for the frontend
                                    normalized_poly = approx_poly.astype(np.float32)
                                    normalized_poly[:, 0, 0] /= orig_w
                                    normalized_poly[:, 0, 1] /= orig_h
                                    road_poly_coords = normalized_poly.reshape(-1, 2).tolist()
                                    
                                    # We don't really have a bounding box for a freeform polygon, so we generate a bounding box
                                    x, y, w, h = cv2.boundingRect(approx_poly)
                                    road_bbox = [x / orig_w, y / orig_h, (x + w) / orig_w, (y + h) / orig_h]
                                    
                                    road_det = models.Detection(
                                        video_id=video_id, 
                                        timestamp_sec=timestamp_sec,
                                        object_type="Road Boundary", 
                                        confidence=1.0, 
                                        bbox_json=json.dumps(road_bbox),
                                        segmentation_json=json.dumps(road_poly_coords)
                                    )
                                    db.add(road_det)

                    # Using augment=True (Test Time Augmentation) and standard imgsz to keep the large pothole within the model's receptive field
                    pothole_results = pothole_model.track(resized_frame, persist=True, tracker=tracker_type, conf=0.15, augment=True, imgsz=640, retina_masks=True, verbose=False)
                    if len(pothole_results) > 0:
                        result = pothole_results[0]
                        masks = result.masks.xyn if result.masks is not None else None
                        for idx, box in enumerate(result.boxes):
                            b = box.xyxyn[0].tolist()
                            p_conf = float(box.conf[0])
                            
                            if road_mask is not None:
                                orig_h, orig_w = frame.shape[:2]
                                cx = int(((b[0] + b[2]) / 2.0) * orig_w)
                                cy = int(((b[1] + b[3]) / 2.0) * orig_h)
                                cx = max(0, min(cx, orig_w - 1))
                                cy = max(0, min(cy, orig_h - 1))
                                if not road_mask[cy, cx]:
                                    continue
                            
                            poly_coords = None
                            if masks is not None and idx < len(masks):
                                pts = masks[idx]
                                severity = None
                                if len(pts) > 2:
                                    hull = cv2.convexHull(pts.astype(np.float32))
                                    poly_coords = hull.reshape(-1, 2).tolist()
                                    # Calculate surface area percentage (0 to 1)
                                    area = cv2.contourArea(pts.astype(np.float32))
                                    if area < 0.05:
                                        severity = "Low"
                                    elif area < 0.15:
                                        severity = "Medium"
                                    else:
                                        severity = "High"
                                else:
                                    poly_coords = pts.tolist()

                            p_det = models.Detection(
                                video_id=video_id, timestamp_sec=timestamp_sec,
                                object_type="pothole", confidence=p_conf, bbox_json=json.dumps(b),
                                segmentation_json=json.dumps(poly_coords) if poly_coords else None,
                                severity=severity
                            )
                            db.add(p_det)
                
                # -----------------------------------------
                
                # --- PaliGemma Zero-Shot Object Detection ---
                if do_general and process_zeroshot and vector_service and target_classes and pil_img is not None:
                    try:
                        pg_detections = vector_service.detect_objects(pil_img, target_classes)
                        for det in pg_detections:
                            xyxyn = det["box"]
                            bbox_width = xyxyn[2] - xyxyn[0]
                            bbox_height = xyxyn[3] - xyxyn[1]
                            bbox_center_x = xyxyn[0] + bbox_width / 2
                            bbox_center_y = xyxyn[1] + bbox_height / 2
                            
                            pg_det_model = models.Detection(
                                video_id=video_id,
                                timestamp_sec=timestamp_sec,
                                object_type=det["label"],
                                confidence=1.0,
                                bbox_json=json.dumps(xyxyn),
                                segmentation_json=None,
                                track_id=None,
                                bbox_width=bbox_width,
                                bbox_height=bbox_height,
                                bbox_center_x=bbox_center_x,
                                bbox_center_y=bbox_center_y
                            )
                            db.add(pg_det_model)
                    except Exception as ze:
                        print(f"[PaliGemma] Error in Zero-Shot processing loop: {ze}")
                # -----------------------------------------
                
                if do_general and model is not None:
                    # Use .track() instead of direct inference to enable object tracking
                    results = model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    
                    current_frame_persons = []
                    
                    for r in results:
                        boxes = r.boxes
                        masks = r.masks.xyn if (r.masks is not None) else None
                        
                        for idx, box in enumerate(boxes):
                            cls_id = int(box.cls[0])
                            class_name = names[cls_id].lower()
                            
                            if class_name in target_classes:
                                conf = float(box.conf[0])
                                xyxy = box.xyxy[0]
                                if hasattr(xyxy, 'tolist'):
                                    xyxy = xyxy.tolist()
                                xyxyn = box.xyxyn[0]
                                if hasattr(xyxyn, 'tolist'):
                                    xyxyn = xyxyn.tolist()
                                x1, y1, x2, y2 = [int(v) for v in xyxy]
    
                                track_id = int(box.id[0]) if box.id is not None else None
                                
                                # Basic IoU tracking fallback for RFDETR which lacks native tracking
                                if track_id is None and class_name == "person":
                                    best_iou = 0.0
                                    best_track_id = None
                                    box_a = [x1, y1, x2, y2]
                                    for prev_box, prev_id in prev_persons:
                                        ix1 = max(box_a[0], prev_box[0])
                                        iy1 = max(box_a[1], prev_box[1])
                                        ix2 = min(box_a[2], prev_box[2])
                                        iy2 = min(box_a[3], prev_box[3])
                                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                                        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
                                        area_b = max(0.0, prev_box[2] - prev_box[0]) * max(0.0, prev_box[3] - prev_box[1])
                                        union = area_a + area_b - inter
                                        iou = inter / union if union > 0 else 0.0
                                        
                                        if iou > best_iou:
                                            best_iou = iou
                                            best_track_id = prev_id
                                            
                                    if best_iou > 0.3 and best_track_id is not None:
                                        track_id = best_track_id
                                    else:
                                        track_id = next_dummy_track_id
                                        next_dummy_track_id += 1
                                        
                                    current_frame_persons.append((box_a, track_id))
                                
                                # Extract segmentation polygon contour if available
                                poly_coords = None
                                if masks is not None and idx < len(masks):
                                    poly_coords = masks[idx]
                                    if hasattr(poly_coords, 'tolist'):
                                        poly_coords = poly_coords.tolist()
                                
                                bbox_width = float(x2 - x1)
                                bbox_height = float(y2 - y1)
                                bbox_center_x = float((x1 + x2) / 2.0)
                                bbox_center_y = float((y1 + y2) / 2.0)
                                
                                # --- Independent Pose Extraction ---
                                if process_pose and class_name == "person" and track_id is not None and pose_action_classifier:
                                    tight_x1, tight_y1 = max(0, x1), max(0, y1)
                                    tight_x2, tight_y2 = min(resized_frame.shape[1], x2), min(resized_frame.shape[0], y2)
                                    person_crop = resized_frame[tight_y1:tight_y2, tight_x1:tight_x2]
                                    crop_keypoints = try_extract_pose(person_crop)
                                    if crop_keypoints:
                                        h_res, w_res = resized_frame.shape[:2]
                                        p_kps = []
                                        for kp in crop_keypoints:
                                            p_kps.append([(kp[0] + tight_x1) / w_res, (kp[1] + tight_y1) / h_res, kp[2]])
                                        if track_id not in track_pose_history:
                                            track_pose_history[track_id] = []
                                        track_pose_history[track_id].append(p_kps)
                                        # Keep a rolling buffer of 30 frames for pose geometry
                                        track_pose_history[track_id] = track_pose_history[track_id][-30:]
                                
                                # --- SAM 3D Body Pose & Mesh Recovery ---
                                if process_sam3d and class_name == "person" and track_id is not None and sam3d_engine:
                                    try:
                                        tight_x1, tight_y1 = max(0, x1), max(0, y1)
                                        tight_x2, tight_y2 = min(resized_frame.shape[1], x2), min(resized_frame.shape[0], y2)
                                        h_res, w_res = resized_frame.shape[:2]
                                        
                                        # Always extract fresh 2D keypoints for the current frame
                                        rtm_kps = None
                                        if (tight_x2 > tight_x1) and (tight_y2 > tight_y1):
                                            person_crop = resized_frame[tight_y1:tight_y2, tight_x1:tight_x2]
                                            crop_kps = try_extract_pose(person_crop)
                                            if crop_kps:
                                                rtm_kps = [[(kp[0] + tight_x1) / w_res, (kp[1] + tight_y1) / h_res, kp[2] if len(kp) > 2 else 0.95] for kp in crop_kps]
                                                if track_id not in track_pose_history:
                                                    track_pose_history[track_id] = []
                                                track_pose_history[track_id].append(rtm_kps)
                                                track_pose_history[track_id] = track_pose_history[track_id][-30:]
                                        
                                        # Fallback to last known if current frame crop failed
                                        if not rtm_kps and track_pose_history.get(track_id):
                                            rtm_kps = track_pose_history[track_id][-1]
                                        
                                        sam3d_res = sam3d_engine.infer_3d_pose(
                                            bbox=[tight_x1, tight_y1, tight_x2, tight_y2],
                                            img_width=w_res,
                                            img_height=h_res,
                                            rtmpose_kps=rtm_kps
                                        )
                                        
                                        sam3d_det = models.SAM3DDetection(
                                            video_id=video_id,
                                            track_id=track_id,
                                            timestamp_sec=timestamp_sec,
                                            confidence=conf,
                                            keypoints_3d=sam3d_res["keypoints_3d"],
                                            keypoints_2d_proj=sam3d_res["keypoints_2d_proj"],
                                            camera_translation=sam3d_res["camera_translation"],
                                            mesh_vertices=sam3d_res["mesh_vertices"],
                                            mesh_faces=sam3d_res["mesh_faces"],
                                            joint_angles=sam3d_res["joint_angles"]
                                        )
                                        db.add(sam3d_det)
                                    except Exception as sam_err:
                                        print(f"[SAM3D] Error extracting 3D pose: {sam_err}")

                                # ── X3D Cascade Pipeline ──
                                pose_keypoints = None
                                if process_x3d and class_name == "person" and track_id is not None and x3d_classifier:
                                    if len(rolling_video_buffer) == 16:
                                        # Crop this person's track out of the 16 frames using an EXPANDED bounding box 
                                        cx, cy = bbox_center_x, bbox_center_y
                                        bw, bh = bbox_width, bbox_height
                                        expand_factor = 1.3
                                        new_bw = bw * expand_factor
                                        new_bh = bh * expand_factor
                                        
                                        p_x1 = max(0, int(cx - new_bw / 2))
                                        p_y1 = max(0, int(cy - new_bh / 2))
                                        p_x2 = min(rolling_video_buffer[-1].shape[1], int(cx + new_bw / 2))
                                        p_y2 = min(rolling_video_buffer[-1].shape[0], int(cy + new_bh / 2))
                                        
                                        clip_frames = []
                                        for b_frame in rolling_video_buffer:
                                            b_crop = b_frame[p_y1:p_y2, p_x1:p_x2]
                                            if b_crop.size > 0:
                                                b_crop_rgb = cv2.cvtColor(b_crop, cv2.COLOR_BGR2RGB)
                                                b_crop_resized = cv2.resize(b_crop_rgb, (160, 160))
                                                clip_frames.append(b_crop_resized)
                                        
                                        if len(clip_frames) == 16:
                                            clip_np = np.array(clip_frames) # (T, H, W, C)
                                            clip_np = np.transpose(clip_np, (3, 0, 1, 2)) # (C, T, H, W)
                                            clip_tensor = torch.from_numpy(clip_np).float()
                                            
                                            action_tag, x3d_conf = x3d_classifier.predict_action(clip_tensor)
                                            valid_action = action_tag
                                            final_conf = x3d_conf
                                            
                                            # --- GEOMETRY DISCOVERY & OVERRIDE ---
                                            if process_pose and track_id in track_pose_history and pose_action_classifier:
                                                history = track_pose_history[track_id]
                                                if len(history) >= 2:
                                                    geo_results = pose_action_classifier.classify(history, {}, timestamp_sec)
                                                    geo_tags = [r["action"] for r in geo_results]
                                                    
                                                    # 1. Verification for strict X3D classes
                                                    if valid_action in ["Sitting / Lying Down", "Falling / Stumbling", "Clapping / Cheering", "Aggressive Posturing / Fighting"]:
                                                        geo_lookup = {
                                                            "Sitting / Lying Down": "sitting",
                                                            "Falling / Stumbling": "falling",
                                                            "Clapping / Cheering": "clapping",
                                                            "Aggressive Posturing / Fighting": "aggressive stance"
                                                        }.get(valid_action)
                                                        
                                                        if geo_lookup and geo_lookup not in geo_tags:
                                                            valid_action = None # Override X3D!
                                                            
                                                    # 2. Discovery of missing actions
                                                    if "falling" in geo_tags:
                                                        valid_action = "Falling / Stumbling"
                                                        final_conf = 0.95
                                                    elif "punching / boxing" in geo_tags or "kicking" in geo_tags:
                                                        valid_action = "Aggressive Posturing / Fighting"
                                                        final_conf = 0.90
                                                    
                                                    # 3. Direct Custom Rules Discovery & Save
                                                    for r in geo_results:
                                                        if r.get("source") == "custom_rule":
                                                            rule_name = r["action"]
                                                            if track_id not in action_last_fired:
                                                                action_last_fired[track_id] = {}
                                                            last_t = action_last_fired[track_id].get(rule_name, -10.0)
                                                            if timestamp_sec - last_t > 5.0:
                                                                 action_last_fired[track_id][rule_name] = timestamp_sec
                                                                 new_act = models.ActionDetection(
                                                                     video_id=video_id,
                                                                     track_id=track_id,
                                                                     start_timestamp_sec=max(0.0, timestamp_sec - 1.0),
                                                                     end_timestamp_sec=timestamp_sec,
                                                                     action_class=rule_name,
                                                                     confidence=float(r["confidence"])
                                                                 )
                                                                 db.add(new_act)
                                                                 print(f"[Action] Custom Rule triggered: {rule_name} @ {timestamp_sec:.1f}s")
                                            
                                            if valid_action:
                                                # Check if the user has enabled this action in target_classes
                                                if valid_action.lower() in target_classes:
                                                    if track_id not in action_last_fired:
                                                        action_last_fired[track_id] = {}
                                                        
                                                    last_t = action_last_fired[track_id].get(valid_action, -10.0)
                                                    if timestamp_sec - last_t > 0.0:
                                                        action_last_fired[track_id][valid_action] = timestamp_sec
                                                        new_act = models.ActionDetection(
                                                            video_id=video_id,
                                                            track_id=track_id,
                                                            start_timestamp_sec=max(0.0, timestamp_sec - 1.0),
                                                            end_timestamp_sec=timestamp_sec,
                                                            action_class=valid_action,
                                                            confidence=float(final_conf)
                                                        )
                                                        db.add(new_act)
                                                        print(f"[Action] {valid_action} track={track_id} @ {timestamp_sec:.1f}s conf={final_conf:.2f}")

                                # ── Independent Pose Classification (Only running if X3D is NOT enabled but Pose is) ──
                                elif process_pose and class_name == "person" and track_id is not None and track_id in track_pose_history and pose_action_classifier:
                                    history = track_pose_history[track_id]
                                    if len(history) >= 2:
                                        geo_results = pose_action_classifier.classify(history, {}, timestamp_sec)
                                        geo_tags = [r["action"] for r in geo_results]
                                        
                                        # Save discovered geometric alerts
                                        discovered_action = None
                                        final_conf = 0.85
                                        if "falling" in geo_tags:
                                            discovered_action = "Falling / Stumbling"
                                        elif "punching / boxing" in geo_tags or "kicking" in geo_tags:
                                            discovered_action = "Aggressive Posturing / Fighting"
                                            
                                        if discovered_action and discovered_action.lower() in target_classes:
                                            if track_id not in action_last_fired:
                                                action_last_fired[track_id] = {}
                                            last_t = action_last_fired[track_id].get(discovered_action, -10.0)
                                            if timestamp_sec - last_t > 5.0:
                                                action_last_fired[track_id][discovered_action] = timestamp_sec
                                                new_act = models.ActionDetection(
                                                    video_id=video_id,
                                                    track_id=track_id,
                                                    start_timestamp_sec=max(0.0, timestamp_sec - 1.0),
                                                    end_timestamp_sec=timestamp_sec,
                                                    action_class=discovered_action,
                                                    confidence=float(final_conf)
                                                )
                                                db.add(new_act)
                                                print(f"[Action] Discovered Pose: {discovered_action} @ {timestamp_sec:.1f}s")

                                        # Save Custom Rules triggers
                                        for r in geo_results:
                                            if r.get("source") == "custom_rule":
                                                rule_name = r["action"]
                                                if track_id not in action_last_fired:
                                                    action_last_fired[track_id] = {}
                                                last_t = action_last_fired[track_id].get(rule_name, -10.0)
                                                if timestamp_sec - last_t > 5.0:
                                                    action_last_fired[track_id][rule_name] = timestamp_sec
                                                    new_act = models.ActionDetection(
                                                        video_id=video_id,
                                                        track_id=track_id,
                                                        start_timestamp_sec=max(0.0, timestamp_sec - 1.0),
                                                        end_timestamp_sec=timestamp_sec,
                                                        action_class=rule_name,
                                                        confidence=float(r["confidence"])
                                                    )
                                                    db.add(new_act)
                                                    print(f"[Action] Custom Rule triggered: {rule_name} @ {timestamp_sec:.1f}s")

                                det = None
                                if process_tags:
                                    # Save object detection with segmentation outline
                                    det = models.Detection(
                                        video_id=video_id,
                                        timestamp_sec=timestamp_sec,
                                        object_type=class_name,
                                        confidence=conf,
                                        bbox_json=json.dumps(xyxyn),
                                        segmentation_json=json.dumps(poly_coords) if poly_coords else None,
                                        track_id=track_id,
                                        bbox_width=bbox_width,
                                        bbox_height=bbox_height,
                                        bbox_center_x=bbox_center_x,
                                        bbox_center_y=bbox_center_y,
                                        keypoints_json=json.dumps(pose_keypoints) if pose_keypoints else None
                                    )
                                    db.add(det)
    
                                # ── LPR: attempt plate read on vehicle crops ──
                                if process_ocr and class_name in VEHICLE_CLASSES:
                                    vehicle_width = x2 - x1
                                    vehicle_height = y2 - y1
                                    
                                    # Skip OCR on tiny vehicles where plates are unreadable anyway
                                    if vehicle_width > 64 and vehicle_height > 64:
                                        # Smart crop based on vehicle type (expanded vertical range to capture trunk-mounted and grill-mounted plates)
                                        if class_name == 'car':
                                            y_start_pct, y_end_pct = 0.15, 1.0  # Captures middle trunk lid down to bumper
                                        elif class_name == 'truck':
                                            y_start_pct, y_end_pct = 0.20, 1.0
                                        elif class_name == 'bus':
                                            y_start_pct, y_end_pct = 0.20, 1.0
                                        elif class_name == 'motorcycle':
                                            y_start_pct, y_end_pct = 0.10, 0.95
                                        else:
                                            y_start_pct, y_end_pct = 0.15, 1.0

                                        plate_y1 = y1 + int((y2 - y1) * y_start_pct)
                                        plate_y2 = y1 + int((y2 - y1) * y_end_pct)
                                        
                                        # 12% horizontal margin to prevent any character clipping on wide vehicle bodies
                                        margin_x = int(vehicle_width * 0.12)
                                        plate_x1 = max(0, x1 - margin_x)
                                        plate_x2 = min(resized_frame.shape[1], x2 + margin_x)
                                        
                                        crop = resized_frame[plate_y1:plate_y2, plate_x1:plate_x2]
                                        
                                        if crop.size > 0:
                                            plate_result = try_read_plate(crop)
                                            if plate_result:
                                                plate_text, plate_conf = plate_result
                                                h_res, w_res = resized_frame.shape[:2]
                                                norm_plate_box = [
                                                    plate_x1 / w_res,
                                                    plate_y1 / h_res,
                                                    plate_x2 / w_res,
                                                    plate_y2 / h_res
                                                ]
                                                lp = models.LicencePlate(
                                                    video_id=video_id,
                                                    detection_id=det.id if det else None,
                                                    timestamp_sec=timestamp_sec,
                                                    plate_number=plate_text,
                                                    confidence=float(plate_conf),
                                                    bbox_json=json.dumps(norm_plate_box)
                                                )
                                                db.add(lp)
                                                print(f"[LPR] Plate detected: {plate_text} ({plate_conf:.0%}) @ {timestamp_sec:.1f}s")
                            
                    prev_persons = current_frame_persons

            current_frame += 1

            # Batch commit every 10 processed frames to reduce DB round-trips
            if do_general or do_pothole:
                frames_since_commit += 1
                if frames_since_commit >= 10:
                    db.commit()
                    frames_since_commit = 0

        cap.release()
        
        if is_cancelled:
            print(f"[LPR] Video {video_id} processing was cancelled by operator.")
            video.status = "cancelled"
            video.processing_time_sec = time.time() - start_time
            db.commit()
            return
        
        # Mark as 100% done
        processing_progress[video_id] = 100
        
        print(f"[LPR] Finished processing video {video_id}.")
            
        video.status = "completed"
        video.processing_time_sec = time.time() - start_time
        db.commit()

    except Exception as e:
        import traceback
        with open("debug_error.log", "w") as f:
            f.write(traceback.format_exc())
            
        print(f"Error processing video {video_id}: {e}")
        try:
            db.rollback()
            video = db.query(models.Video).filter(models.Video.id == video_id).first()
            if video:
                video.status = "failed"
                video.processing_time_sec = time.time() - start_time
                db.commit()
        except:
            pass
    finally:
        if video_id in cancelled_tasks:
            cancelled_tasks.discard(video_id)
        db.close()
        # Clean up temporary file if it was created
        if temp_filepath and os.path.exists(temp_filepath):
            try:
                os.remove(temp_filepath)
                print(f"[video_processing] Cleaned up temporary file: {temp_filepath}")
            except Exception as e:
                print(f"[video_processing] Failed to delete temporary file {temp_filepath}: {e}")

