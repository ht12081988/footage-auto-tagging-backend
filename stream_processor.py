import os
# Configure OpenCV FFmpeg backend options to allow custom segment extensions for YouTube Live and HLS streams
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "allowed_segment_extensions|all"
import cv2
import numpy as np
import time
import json
import threading
from queue import Queue
from PIL import Image
from ultralytics import YOLO
from sqlalchemy.orm import Session
import models
from database import SessionLocal
from model_manager import model_manager

try:
    from vector_search import vector_service
except Exception as ie:
    vector_service = None

# Lazy loader for YOLO/RF-DETR/RT-DETR models to integrate with ModelManager
def load_yolo_model(model_name: str):
    if 'rfdetr' in model_name.lower():
        from video_processing import RFDETRWrapper
        return RFDETRWrapper(model_name)
    elif 'rtdetr' in model_name.lower():
        from ultralytics import RTDETR
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, model_name)
        if os.path.exists(model_path):
            return RTDETR(model_path)
        return RTDETR(model_name)
    else:
        base_dir = os.path.dirname(__file__)
        model_path = os.path.join(base_dir, model_name)
        if not os.path.exists(model_path):
            return YOLO(model_name)
        return YOLO(model_path)

# Map for custom model classes to colors (BGR format)
COLOR_PALETTE = {
    "fire": (0, 0, 255),       # Red
    "smoke": (128, 128, 128),  # Gray
    "violence": (0, 75, 255),  # Orange-Red
    "weapon": (0, 0, 150),     # Dark Red
    "pothole": (255, 255, 0),  # Cyan
    "fall": (255, 0, 255),     # Magenta
    "person": (0, 255, 0),     # Green
    "car": (255, 0, 0),        # Blue
}

COCO_BONES = [
    (15, 13), (13, 11), (16, 14), (14, 12), # Legs
    (11, 12), # Hip bridge
    (5, 11), (6, 12), # Torso sides
    (5, 6), # Shoulder bridge
    (5, 7), (7, 9), (6, 8), (8, 10), # Arms
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 0), (6, 0) # Head / face connection
]

def get_color_for_class(cls_name: str):
    cls_name = cls_name.lower()
    for key, color in COLOR_PALETTE.items():
        if key in cls_name:
            return color
    # Hash-based color generation for consistency and variety (ensuring they are bright enough)
    hash_val = abs(hash(cls_name))
    r = (hash_val % 180) + 50
    g = ((hash_val // 180) % 180) + 50
    b = ((hash_val // 32400) % 180) + 50
    return (b, g, r) # BGR

def get_bbox_list(box):
    if hasattr(box.xyxyn[0], 'tolist'):
        return box.xyxyn[0].tolist()
    return box.xyxyn[0]

def resolve_stream_url(url: str) -> str:
    # Check if the URL is a YouTube link
    if "youtube.com" in url or "youtu.be" in url:
        try:
            import yt_dlp
            print(f"[StreamWorker] Resolving YouTube URL: {url}")
            ydl_opts = {
                "format": "best",
                "quiet": True,
                "no_warnings": True,
            }
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=False)
                if "url" in info:
                    resolved = info["url"]
                    print(f"[StreamWorker] Resolved YouTube URL to direct link: {resolved[:60]}...")
                    return resolved
        except Exception as e:
            print(f"[StreamWorker] Failed to resolve YouTube URL via yt-dlp: {e}")
    return url

class StreamWorker(threading.Thread):
    def __init__(self, stream_id: str, url: str, options: dict):
        super().__init__()
        self.stream_id = stream_id
        self.url = url
        self.options = options
        self.stopped = False
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_detections = []
        self.latest_annotated_jpeg = None
        self.grabber_thread = None
        self.track_pose_history = {} # track_id -> list of normalized keypoints frames
        
        # Performance/fps parameters
        self.fps = 0.0
        self.frame_interval = 0.5 # Process 2 frames per second by default for less laggy detections

        # IoU fallback tracker state for RF-DETR (which has no native tracker IDs)
        self._iou_prev_boxes = {}   # class_name -> list of (abs_bbox, track_id)
        self._iou_next_id = 0       # monotonically increasing global track counter


    def run_grabber(self):
        resolved_url = resolve_stream_url(self.url)
        cap = cv2.VideoCapture(resolved_url)
        if not cap.isOpened():
            print(f"[StreamWorker-{self.stream_id}] Failed to open stream: {resolved_url}")
            self.stopped = True
            return

        # Try to read actual FPS
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps > 0 else 25.0
        frame_delay = 1.0 / self.fps
        print(f"[StreamWorker-{self.stream_id}] Stream opened successfully. FPS: {self.fps}")

        while not self.stopped:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret:
                print(f"[StreamWorker-{self.stream_id}] End of stream or connection lost.")
                # Try reconnecting
                cap.release()
                time.sleep(2)
                resolved_url = resolve_stream_url(self.url)
                cap = cv2.VideoCapture(resolved_url)
                continue
            with self.lock:
                self.latest_frame = frame
            
            # Throttle reading to match real-time FPS
            elapsed = time.time() - start_time
            sleep_time = frame_delay - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
        cap.release()

    def run(self):
        try:
            # 1. Start the frame-grabber thread
            self.grabber_thread = threading.Thread(target=self.run_grabber, daemon=True)
            self.grabber_thread.start()

            # 2. Wait for first frame (up to 15 seconds)
            retries = 0
            while not self.stopped and retries < 150:
                with self.lock:
                    if self.latest_frame is not None:
                        break
                time.sleep(0.1)
                retries += 1

            if self.stopped or self.latest_frame is None:
                print(f"[StreamWorker-{self.stream_id}] Stream worker exiting due to start failure.")
                self.update_stream_status("error")
                return

            # Update stream status to running
            self.update_stream_status("running")

            # 3. Initialize models locally using ModelManager
            db = SessionLocal()
            try:
                # Query Operator & Stream configuration to get defaults
                operator_model = 'yolov8n.pt'
                min_conf = 0.45
                tracker_type = 'bytetrack.yaml'
                stream_db = db.query(models.CameraStream).filter(models.CameraStream.id == self.stream_id).first()
                if stream_db:
                    if stream_db.tracker_type:
                        tracker_type = stream_db.tracker_type
                    if stream_db.operator_id:
                        operator = db.query(models.Operator).filter(models.Operator.id == stream_db.operator_id).first()
                        if operator:
                            if operator.ai_model:
                                operator_model = operator.ai_model
                            if operator.min_confidence is not None:
                                min_conf = operator.min_confidence

                if stream_db and stream_db.custom_confidence is not None:
                    min_conf = float(stream_db.custom_confidence)
            finally:
                db.close()

            # Query target classes if zero-shot classification is enabled
            target_classes = []
            if self.options.get("process_zeroshot", False):
                db_session = SessionLocal()
                try:
                    active_targets = db_session.query(models.TargetClass).filter(models.TargetClass.is_enabled == True).all()
                    target_classes = [t.name.lower() for t in active_targets]
                finally:
                    db_session.close()

            print(f"[StreamWorker-{self.stream_id}] Options: {self.options}")
            print(f"[StreamWorker-{self.stream_id}] Loading AI models: Operator={operator_model}, Conf={min_conf}")
            
            yolo_main = None
            fire_model = None
            violence_model = None
            weapon_model = None
            fall_model = None
            pothole_model = None

            if self.options.get("process_tags", True):
                yolo_main = model_manager.get_model(
                    f"yolo_main_{operator_model}", 
                    lambda: load_yolo_model(operator_model), 
                    required_vram_mb=300
                )
            if self.options.get("process_fire", False):
                fire_model = model_manager.get_model(
                    "yolo_fire", 
                    lambda: load_yolo_model("yolov8-fire.pt"), 
                    required_vram_mb=150
                )
            if self.options.get("process_violence", False):
                violence_model = model_manager.get_model(
                    "yolo_violence", 
                    lambda: load_yolo_model("yolov8-violence.pt"), 
                    required_vram_mb=150
                )
            if self.options.get("process_weapon", False):
                weapon_model = model_manager.get_model(
                    "yolo_weapon", 
                    lambda: load_yolo_model("yolov8-weapon.pt"), 
                    required_vram_mb=150
                )
            if self.options.get("process_fall", False):
                fall_model = model_manager.get_model(
                    "yolo_fall", 
                    lambda: load_yolo_model("yolov8-fall.pt"), 
                    required_vram_mb=150
                )
            if self.options.get("process_pothole", False):
                pothole_model = model_manager.get_model(
                    "yolo_pothole", 
                    lambda: load_yolo_model("Ht-pothole-segments.pt"), 
                    required_vram_mb=200
                )

            print(f"[StreamWorker-{self.stream_id}] Ingestion loop started successfully.")
            
            # --- Action detection state buffers ---
            process_pose = self.options.get("process_pose", False)
            process_x3d = self.options.get("process_x3d", False)
            if process_x3d:
                print(f"[StreamWorker-{self.stream_id}] WARNING: X3D Neural Motion is not supported in real-time streams to save CPU/GPU cycles. Standard RTMPose Rules Engine will run if Pose toggle is enabled.")
            pose_action_classifier = None
            if process_pose:
                try:
                    import pose_action_classifier
                except Exception as pac_err:
                    print(f"[StreamWorker] pose_action_classifier load error: {pac_err}")
            self.track_pose_history.clear()  # track_id -> list of keypoints frames
            action_last_fired   = {}  # track_id -> {action_label -> last_timestamp}

            last_process_time = time.time()
            while not self.stopped:
                now = time.time()
                # Enforce analysis rate (e.g. 1 FPS)
                if now - last_process_time < self.frame_interval:
                    time.sleep(0.01)
                    continue
                
                with self.lock:
                    frame = self.latest_frame
                if frame is None:
                    continue

                last_process_time = now
                h_f, w_f = frame.shape[:2]

                # Resize standard resolution for faster processing if needed
                if w_f > 1280:
                    scale = 1280.0 / w_f
                    resized_frame = cv2.resize(frame, (int(w_f * scale), int(h_f * scale)))
                else:
                    resized_frame = frame.copy()

                # We will gather all detections to save in database and to draw
                detections_to_save = []
                
                # --- PIL Image for Semantic/ZeroShot ---
                pil_img = None
                if (self.options.get("process_semantic", False) or self.options.get("process_zeroshot", False)) and vector_service:
                    try:
                        rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
                        pil_img = Image.fromarray(rgb_frame)
                    except Exception as pe:
                        print(f"[StreamWorker] PIL Image creation error: {pe}")

                # --- 0. Semantic Search (BLIP Embedding & Captions) ---
                if self.options.get("process_semantic", False) and vector_service and pil_img is not None:
                    try:
                        emb = vector_service.get_image_embedding(pil_img)
                        caption = vector_service.generate_caption(pil_img)
                        db_session = SessionLocal()
                        try:
                            frame_emb = models.FrameEmbedding(
                                camera_stream_id=self.stream_id,
                                timestamp_sec=time.time(),
                                embedding=emb,
                                caption=caption
                            )
                            db_session.add(frame_emb)
                            db_session.commit()
                        finally:
                            db_session.close()
                    except Exception as se:
                        print(f"[StreamWorker] Semantic processing error: {se}")

                # --- 1. Object Tagging Model (YOLO/RF-DETR) ---
                if yolo_main:
                    # Reset per-frame IoU boxes so only current frame boxes are used for matching next frame
                    current_frame_iou_boxes = {}
                    res = yolo_main.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for idx, box in enumerate(res[0].boxes):
                            b = get_bbox_list(box) # Normalized safely
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = yolo_main.names.get(c, "unknown")
                            
                            # Extract track ID from YOLO tracker (None for RF-DETR)
                            track_id = None
                            if box.id is not None:
                                track_id = int(box.id[0])

                            # IoU fallback tracker for RF-DETR (and any model lacking native IDs)
                            if track_id is None:
                                x1n, y1n, x2n, y2n = b
                                ah, aw = resized_frame.shape[:2]
                                box_abs = [x1n * aw, y1n * ah, x2n * aw, y2n * ah]
                                prev = self._iou_prev_boxes.get(class_name, [])
                                best_iou, best_id = 0.0, None
                                for pb, pid in prev:
                                    ix1 = max(box_abs[0], pb[0]); iy1 = max(box_abs[1], pb[1])
                                    ix2 = min(box_abs[2], pb[2]); iy2 = min(box_abs[3], pb[3])
                                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                                    area_a = max(0.0, box_abs[2]-box_abs[0]) * max(0.0, box_abs[3]-box_abs[1])
                                    area_b = max(0.0, pb[2]-pb[0]) * max(0.0, pb[3]-pb[1])
                                    union = area_a + area_b - inter
                                    iou = inter / union if union > 0 else 0.0
                                    if iou > best_iou:
                                        best_iou, best_id = iou, pid
                                if best_iou > 0.25 and best_id is not None:
                                    track_id = best_id
                                else:
                                    track_id = self._iou_next_id
                                    self._iou_next_id += 1
                                # Collect into current-frame dict (will replace prev after loop)
                                if class_name not in current_frame_iou_boxes:
                                    current_frame_iou_boxes[class_name] = []
                                current_frame_iou_boxes[class_name].append((box_abs, track_id))
                            
                            # Extract mask coordinates if available
                            poly_coords = None
                            if hasattr(res[0], 'masks') and res[0].masks is not None:
                                if hasattr(res[0].masks, 'xyn') and len(res[0].masks.xyn) > idx:
                                    poly_coords = res[0].masks.xyn[idx]
                                    if len(poly_coords) == 0:
                                        poly_coords = None

                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b, "mask": poly_coords, "track_id": track_id
                            })

                            # Plate OCR Integration
                            if self.options.get("process_ocr", False) and class_name in ['car', 'truck', 'bus', 'motorcycle']:
                                try:
                                    x1_n, y1_n, x2_n, y2_n = b
                                    orig_h, orig_w = resized_frame.shape[:2]
                                    vx1, vy1, vx2, vy2 = int(x1_n * orig_w), int(y1_n * orig_h), int(x2_n * orig_w), int(y2_n * orig_h)
                                    v_w = vx2 - vx1
                                    v_h = vy2 - vy1
                                    if v_w > 64 and v_h > 64:
                                        y_start_pct, y_end_pct = 0.15, 1.0
                                        if class_name == 'motorcycle':
                                            y_start_pct, y_end_pct = 0.10, 0.95
                                        
                                        plate_y1 = vy1 + int(v_h * y_start_pct)
                                        plate_y2 = vy1 + int(v_h * y_end_pct)
                                        margin_x = int(v_w * 0.12)
                                        plate_x1 = max(0, vx1 - margin_x)
                                        plate_x2 = min(orig_w, vx2 + margin_x)
                                        
                                        crop = resized_frame[plate_y1:plate_y2, plate_x1:plate_x2]
                                        if crop.size > 0:
                                            from video_processing import try_read_plate
                                            plate_res = try_read_plate(crop)
                                            if plate_res:
                                                 plate_text, plate_conf = plate_res
                                                 # Append as inline detection for display
                                                 detections_to_save.append({
                                                     "type": f"plate: {plate_text}",
                                                     "conf": float(plate_conf),
                                                     "bbox": b
                                                 })
                                                 # --- ALSO write to dedicated licence_plates table ---
                                                 try:
                                                     lp_session = SessionLocal()
                                                     try:
                                                         lp = models.LicencePlate(
                                                             camera_stream_id=self.stream_id,
                                                             timestamp_sec=time.time(),
                                                             plate_number=plate_text,
                                                             confidence=float(plate_conf),
                                                             bbox_json=json.dumps(list(b))
                                                         )
                                                         lp_session.add(lp)
                                                         lp_session.commit()
                                                         print(f"[StreamWorker] Plate saved: {plate_text} ({plate_conf:.0%})")
                                                     finally:
                                                         lp_session.close()
                                                 except Exception as lp_err:
                                                     print(f"[StreamWorker] LicencePlate DB error: {lp_err}")
                                except Exception as plate_err:
                                    print(f"[StreamWorker] LPR error: {plate_err}")

                    # Advance IoU tracker state: replace prev with this frame's boxes
                    self._iou_prev_boxes = current_frame_iou_boxes

                    # --- Pose + Action Detection (per tracked person) ---
                    if process_pose and pose_action_classifier:
                        try:
                            from video_processing import try_extract_pose
                            for d in list(detections_to_save):
                                if d["type"] != "person" or d.get("track_id") is None:
                                    continue
                                tid = d["track_id"]
                                x1n, y1n, x2n, y2n = d["bbox"]
                                ah, aw = resized_frame.shape[:2]
                                px1 = max(0, int(x1n * aw)); py1 = max(0, int(y1n * ah))
                                px2 = min(aw, int(x2n * aw)); py2 = min(ah, int(y2n * ah))
                                person_crop = resized_frame[py1:py2, px1:px2]
                                if person_crop.size == 0:
                                    continue
                                kps = try_extract_pose(person_crop)
                                if not kps:
                                    continue
                                # Normalize keypoints to frame coordinates
                                norm_kps = [[(kp[0]+px1)/aw, (kp[1]+py1)/ah, kp[2]] for kp in kps]
                                with self.lock:
                                    if tid not in self.track_pose_history:
                                        self.track_pose_history[tid] = []
                                    self.track_pose_history[tid].append(norm_kps)
                                    self.track_pose_history[tid] = self.track_pose_history[tid][-30:]
                                    pose_history_len = len(self.track_pose_history[tid])
                                    pose_history_copy = list(self.track_pose_history[tid])

                                if pose_history_len >= 16:
                                    now_ts = time.time()
                                    last_for_track = action_last_fired.setdefault(tid, {})
                                    results = pose_action_classifier.classify(pose_history_copy, last_for_track, now_ts)
                                    if results:
                                        top_res = results[0]
                                        action_label = top_res["action"]
                                        action_conf = top_res["confidence"]
                                        ad_session = SessionLocal()
                                        try:
                                            ad = models.ActionDetection(
                                                camera_stream_id=self.stream_id,
                                                track_id=tid,
                                                start_timestamp_sec=now_ts - 2.0,
                                                end_timestamp_sec=now_ts,
                                                action_class=action_label,
                                                confidence=float(action_conf)
                                            )
                                            ad_session.add(ad)
                                            ad_session.commit()
                                            print(f"[StreamWorker] Action: person #{tid} -> {action_label} ({action_conf:.0%})")
                                        finally:
                                            ad_session.close()

                        except Exception as action_err:
                            print(f"[StreamWorker] Action detection error: {action_err}")

                # --- 1.5 Zero-Shot Object Detection (PaliGemma) ---
                if self.options.get("process_zeroshot", False) and vector_service and target_classes and pil_img is not None:
                    try:
                        pg_detections = vector_service.detect_objects(pil_img, target_classes)
                        for det in pg_detections:
                            xyxyn = det["box"]
                            detections_to_save.append({
                                "type": det["label"],
                                "conf": 1.0,
                                "bbox": xyxyn
                            })
                    except Exception as ze:
                        print(f"[StreamWorker] Zero-Shot processing error: {ze}")

                # 2. Fire Model
                if fire_model:
                    res = fire_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for box in res[0].boxes:
                            b = get_bbox_list(box)
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = fire_model.names.get(c, "fire")
                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b
                            })

                # 3. Violence Model
                if violence_model:
                    res = violence_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for box in res[0].boxes:
                            b = get_bbox_list(box)
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = violence_model.names.get(c, "violence")
                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b
                            })

                # 4. Weapon Model
                if weapon_model:
                    res = weapon_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for box in res[0].boxes:
                            b = get_bbox_list(box)
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = weapon_model.names.get(c, "weapon")
                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b
                            })

                # 5. Fall Model
                if fall_model:
                    res = fall_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for box in res[0].boxes:
                            b = get_bbox_list(box)
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = fall_model.names.get(c, "fall")
                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b
                            })

                # 6. Pothole Model
                if pothole_model:
                    res = pothole_model.track(resized_frame, persist=True, tracker=tracker_type, conf=min_conf, verbose=False)
                    if len(res) > 0 and res[0].boxes:
                        for idx, box in enumerate(res[0].boxes):
                            b = get_bbox_list(box)
                            c = int(box.cls[0])
                            conf = float(box.conf[0])
                            class_name = pothole_model.names.get(c, "pothole")
                            
                            # Extract mask coordinates if available
                            poly_coords = None
                            if hasattr(res[0], 'masks') and res[0].masks is not None:
                                if hasattr(res[0].masks, 'xyn') and len(res[0].masks.xyn) > idx:
                                    poly_coords = res[0].masks.xyn[idx]
                                    if len(poly_coords) == 0:
                                        poly_coords = None

                            detections_to_save.append({
                                "type": class_name, "conf": conf, "bbox": b, "mask": poly_coords
                            })

                # Save detections to database in real-time
                if detections_to_save:
                    db_session = SessionLocal()
                    try:
                        for d in detections_to_save:
                            # Convert normalized bbox to absolute values for bbox_center calculation
                            x1, y1, x2, y2 = d["bbox"]
                            width = x2 - x1
                            height = y2 - y1
                            cx = x1 + (width / 2.0)
                            cy = y1 + (height / 2.0)

                            det_model = models.Detection(
                                camera_stream_id=self.stream_id,
                                timestamp_sec=time.time(), # Use real epoch time for streams
                                object_type=d["type"],
                                confidence=d["conf"],
                                bbox_json=json.dumps(d["bbox"]),
                                bbox_center_x=cx,
                                bbox_center_y=cy,
                                bbox_width=width,
                                bbox_height=height,
                                segmentation_json=json.dumps(d["mask"]) if d.get("mask") is not None else None,
                                track_id=d.get("track_id"),
                            )
                            db_session.add(det_model)
                        db_session.commit()
                    except Exception as db_err:
                        print(f"Error saving stream detections: {db_err}")
                    finally:
                        db_session.close()

                # Store the latest detections under lock
                with self.lock:
                    self.latest_detections = detections_to_save

            # Update stream status to stopped
            self.update_stream_status("stopped")
        except Exception as e:
            import traceback
            print(f"[StreamWorker-{self.stream_id}] Thread crashed: {e}")
            try:
                with open("debug_stream_error.log", "a") as f:
                    f.write(f"\n--- THREAD CRASH (Stream {self.stream_id}) ---\n{traceback.format_exc()}\n")
            except:
                pass
            self.update_stream_status("error")
        finally:
            self.stopped = True

    def get_annotated_jpeg(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            frame = self.latest_frame.copy()
            detections = list(self.latest_detections)

        h_f, w_f = frame.shape[:2]
        # Resize standard resolution for faster processing if needed
        if w_f > 1280:
            scale = 1280.0 / w_f
            resized_frame = cv2.resize(frame, (int(w_f * scale), int(h_f * scale)))
        else:
            resized_frame = frame.copy()

        ann_h, ann_w = resized_frame.shape[:2]

        for d in detections:
            color = get_color_for_class(d["type"])
            mask_pts = d.get("mask")
            
            x1, y1, x2, y2 = d["bbox"]
            px1, py1 = int(x1 * ann_w), int(y1 * ann_h)
            px2, py2 = int(x2 * ann_w), int(y2 * ann_h)

            if mask_pts is not None and len(mask_pts) > 0:
                # Convert normalized mask coordinates back to pixels
                pts = np.array([[int(pt[0] * ann_w), int(pt[1] * ann_h)] for pt in mask_pts], dtype=np.int32)
                pts = pts.reshape((-1, 1, 2))
                
                # Draw semi-transparent overlay polygon (very light 15% fill)
                overlay = resized_frame.copy()
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.15, resized_frame, 0.85, 0, resized_frame)
                
                # Draw solid, crisp border directly on the blended frame (not transparent)
                cv2.polylines(resized_frame, [pts], True, color, 2)
            else:
                # Draw standard bounding box rectangle
                cv2.rectangle(resized_frame, (px1, py1), (px2, py2), color, 2)

            # Draw pose skeletons if enabled
            if self.options.get("process_pose", False) and d["type"] == "person" and d.get("track_id") is not None:
                tid = d["track_id"]
                with self.lock:
                    history = self.track_pose_history.get(tid)
                    kps = history[-1] if history else None
                
                if kps:
                    # Draw bones
                    for bone in COCO_BONES:
                        kp1 = kps[bone[0]]
                        kp2 = kps[bone[1]]
                        if kp1[2] > 0.25 and kp2[2] > 0.25:
                            pt1 = (int(kp1[0] * ann_w), int(kp1[1] * ann_h))
                            pt2 = (int(kp2[0] * ann_w), int(kp2[1] * ann_h))
                            cv2.line(resized_frame, pt1, pt2, (0, 255, 0), 2)
                    # Draw joint dots
                    for i in range(17):
                        kp = kps[i]
                        if kp[2] > 0.25:
                            pt = (int(kp[0] * ann_w), int(kp[1] * ann_h))
                            cv2.circle(resized_frame, pt, 3, (0, 255, 255), -1)

            # Draw text badge: black background for maximum readability, with colored left border accent
            track_label = f"{d['type']} #{d['track_id']}" if d.get("track_id") is not None else d["type"]
            label = f"{track_label} {int(d['conf']*100)}%"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            
            # Dark badge body
            cv2.rectangle(resized_frame, (px1, py1 - text_height - 8), (px1 + text_width + 6, py1), (15, 15, 15), -1)
            # Left colored border accent
            cv2.rectangle(resized_frame, (px1, py1 - text_height - 8), (px1 + 3, py1), color, -1)
            # White text
            cv2.putText(resized_frame, label, (px1 + 6, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # Draw "LIVE" watermark
        cv2.circle(resized_frame, (30, 30), 8, (0, 0, 255), -1)
        cv2.putText(resized_frame, "LIVE ANALYSIS", (48, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

        # Encode as JPEG
        ret, jpeg = cv2.imencode('.jpg', resized_frame)
        if ret:
            return jpeg.tobytes()
        return None

    def update_stream_status(self, status: str):
        db = SessionLocal()
        try:
            stream = db.query(models.CameraStream).filter(models.CameraStream.id == self.stream_id).first()
            if stream:
                stream.status = status
                db.commit()
        except Exception as e:
            print(f"Error updating stream status: {e}")
        finally:
            db.close()

class StreamManager:
    def __init__(self):
        self.active_workers = {}

    def start_stream(self, stream_id: str, url: str, options: dict):
        if stream_id in self.active_workers:
            # Already running, stop it first
            self.stop_stream(stream_id)

        print(f"[StreamManager] Starting live stream {stream_id} -> {url}")
        worker = StreamWorker(stream_id, url, options)
        self.active_workers[stream_id] = worker
        worker.start()
        return True

    def stop_stream(self, stream_id: str):
        if stream_id in self.active_workers:
            print(f"[StreamManager] Stopping live stream {stream_id}")
            worker = self.active_workers[stream_id]
            worker.stopped = True
            worker.join(timeout=3)
            del self.active_workers[stream_id]
            return True
        return False

    def get_feed(self, stream_id: str):
        worker = self.active_workers.get(stream_id)
        if not worker:
            return None
        
        # Generator for multipart response
        def frame_generator():
            while not worker.stopped:
                frame_data = worker.get_annotated_jpeg()
                if frame_data is not None:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_data + b'\r\n')
                time.sleep(0.04) # Serve around 25 FPS max
        
        return frame_generator

# Global instance
stream_manager = StreamManager()
