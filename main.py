from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Depends, HTTPException, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import shutil
import os
import uuid
from uuid import UUID
import httpx

# Simple manual helper to load environment variables from .env if present
def load_env_file():
    if os.path.exists(".env"):
        with open(".env", "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        val = parts[1].strip().strip('"').strip("'")
                        # Only load specific Vercel Blob keys to prevent touching DB configuration
                        if key in ["BLOB_READ_WRITE_TOKEN", "VERCEL_BLOB_TOKEN"]:
                            os.environ[key] = val

load_env_file()

# Clean up incorrect DATABASE_URL if it was injected from .env in a previous hot-reload
if os.environ.get("DATABASE_URL") == "postgresql://postgres:postgres@localhost:5432/footage_auto_tagging":
    del os.environ["DATABASE_URL"]

import models
import schemas
from database import engine, get_db
from video_processing import process_video_task, UPLOAD_DIR
import auth

from fastapi.staticfiles import StaticFiles

# Create database tables if they don't exist
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="CCTV Auto-Tagging API - Vigilant.ai")

# ── In-memory progress store (video_id -> 0-100) ─────────────────────────────
from progress_store import processing_progress, cancelled_tasks



@app.on_event("startup")
def seed_default_admin():
    """Create a default admin operator if no operators exist yet."""
    from database import SessionLocal
    db = SessionLocal()
    try:
        existing = db.query(models.Operator).first()
        if not existing:
            auth.create_operator(
                db,
                email="admin@sentinel.sys",
                password="sentinel123",
                full_name="Default Admin",
                role="admin",
            )
            print("[SEED] Default admin created: admin@sentinel.sys / sentinel123")
            
        # Seed 80 COCO classes
        coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
            'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
            'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
            'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
            'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
            'hair drier', 'toothbrush'
        ]
        
        existing_targets = db.query(models.TargetClass).count()
        if existing_targets == 0:
            default_active = ['person', 'car', 'backpack', 'handbag', 'bicycle', 'cow', 'traffic light']
            new_targets = []
            for cls in coco_classes:
                new_targets.append(models.TargetClass(
                    name=cls,
                    is_enabled=(cls in default_active)
                ))
            db.bulk_save_objects(new_targets)
            db.commit()
            print("[SEED] 80 default COCO target classes seeded.")
            
        # Seed 17 Activity classes
        activity_classes = [
            "walking / moving",
            "running / sprinting",
            "falling / stumbling",
            "aggressive posturing / fighting",
            "sitting / lying down",
            "climbing",
            "eating / drinking",
            "clapping / cheering",
            "jumping / erratic movement",
            "behaving suspiciously",
            "playing sports & athletics",
            "playing musical instruments",
            "engaging in hobbies & crafts",
            "doing household chores",
            "performing manual labor",
            "grooming / personal care",
            "socializing / interacting"
        ]
        for act in activity_classes:
            existing_act = db.query(models.TargetClass).filter(models.TargetClass.name == act).first()
            if not existing_act:
                db.add(models.TargetClass(
                    name=act,
                    is_enabled=True
                ))
        db.commit()
        print("[SEED] Activity target classes verified and seeded.")

        # Seed default custom rules
        existing_rules = db.query(models.CustomRule).count()
        if existing_rules == 0:
            default_rules = [
                models.CustomRule(
                    name="Fallen / Prostrate",
                    description="Detects a fallen or lying down subject based on torso angle or body orientation.",
                    logical_operator="OR",
                    conditions_json=[
                        {"metric": "BODY_ORIENTATION_ANGLE", "operator": ">", "value": 70},
                        {"metric": "TORSO_ANGLE_VERT", "operator": ">", "value": 75}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Crouching / Sneaking",
                    description="Detects crouching or sneaking using combined knee-bend and vertical torso angle.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "KNEE_ANGLE", "operator": "<", "value": 110},
                        {"metric": "TORSO_ANGLE_VERT", "operator": ">", "value": 40}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Phone Use (Operator Slouch)",
                    description="Detects possible phone call or operator slouching/head-down behaviour.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "HEAD_FORWARD_LEAN", "operator": ">", "value": 0.20},
                        {"metric": "GAZE_ALIGNMENT", "operator": "<", "value": -15}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Fast Running / Sprinting",
                    description="Detects fast running or sprinting based on bent arm pumping, forward torso lean, wide stance stride, and forward head position.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "ELBOW_ANGLE", "operator": "<", "value": 105.0},
                        {"metric": "TORSO_ANGLE_VERT", "operator": ">", "value": 18.0},
                        {"metric": "STANCE_WIDTH_RATIO", "operator": ">", "value": 1.4},
                        {"metric": "HEAD_FORWARD_LEAN", "operator": ">", "value": 0.12}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Jogging / Quick Motion",
                    description="Detects active jogging or quick motion based on bent arm flexion and knee angle turnover.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "ELBOW_ANGLE", "operator": "<", "value": 125.0},
                        {"metric": "KNEE_ANGLE", "operator": "<", "value": 150.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Falling / Slip",
                    description="Detects a rapid fall or slip based on body orientation tilt and hip drop speed.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "BODY_ORIENTATION_ANGLE", "operator": ">", "value": 65},
                        {"metric": "HIP_DROP_SPEED", "operator": ">", "value": 0.05}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Aggressive Stance / Threat",
                    description="Detects wide foot stance spread paired with raised fists, suppressed when sitting.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "STANCE_WIDTH_RATIO", "operator": ">", "value": 1.4},
                        {"metric": "FISTS_RAISED", "operator": "==", "value": 1.0},
                        {"metric": "IS_SITTING", "operator": "==", "value": 0.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Punching / Fight Motion",
                    description="Detects fast arm velocity with raised fists, suppressed when sitting.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "WRIST_VELOCITY", "operator": ">", "value": 0.06},
                        {"metric": "FISTS_RAISED", "operator": "==", "value": 1.0},
                        {"metric": "IS_SITTING", "operator": "==", "value": 0.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Eating / Drinking",
                    description="Detects hand-to-mouth proximity, suppressed when moving fast.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "WRIST_TO_FACE_DIST_RATIO", "operator": "<", "value": 0.28},
                        {"metric": "IS_MOVING_FAST", "operator": "==", "value": 0.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Phone Call",
                    description="Detects hand-to-ear proximity for call behaviour.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "WRIST_TO_EAR_DIST_RATIO", "operator": "<", "value": 0.14}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Hugging",
                    description="Detects wrists crossing midline, suppressed when sitting.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "WRISTS_MIDLINE_CROSS", "operator": "==", "value": 1.0},
                        {"metric": "IS_SITTING", "operator": "==", "value": 0.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Jumping / Suspicious Entry",
                    description="Detects ankles raised above hip center level.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "ANKLES_ABOVE_HIP", "operator": "==", "value": 1.0}
                    ],
                    is_enabled=True
                ),
                models.CustomRule(
                    name="Hand Waving / Alerting",
                    description="Detects lateral wrist reversals with raised arms.",
                    logical_operator="AND",
                    conditions_json=[
                        {"metric": "HAND_WAVE_REVERSALS", "operator": ">=", "value": 1.0},
                        {"metric": "FISTS_RAISED", "operator": "==", "value": 1.0}
                    ],
                    is_enabled=True
                )
            ]
            db.bulk_save_objects(default_rules)
            db.commit()
            print("[SEED] Default custom rules seeded successfully.")
            
    finally:
        db.close()

app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "http://localhost:3002",
        "http://127.0.0.1:3002",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Auth Routes ─────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=schemas.OperatorResponse)
def register_operator(payload: schemas.OperatorCreate, db: Session = Depends(get_db)):
    """Register a new operator account."""
    existing = auth.get_operator_by_email(db, payload.email)
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered.")
    op = auth.create_operator(
        db,
        email=payload.email,
        password=payload.password,
        full_name=payload.full_name or "",
        role=payload.role or "operator",
    )
    return op


@app.post("/auth/login", response_model=schemas.LoginResponse)
def login_operator(payload: schemas.OperatorLogin, db: Session = Depends(get_db)):
    """Authenticate an operator and return their profile."""
    op = auth.authenticate_operator(db, payload.email, payload.password)
    if not op:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    return {"message": "Login successful", "operator": op}


@app.get("/auth/operators", response_model=list[schemas.OperatorResponse])
def list_operators(db: Session = Depends(get_db)):
    """List all registered operators (admin use)."""
    return db.query(models.Operator).all()


# ── Video Routes ─────────────────────────────────────────────────────────────

async def upload_to_vercel_blob_stream(file: UploadFile, filename: str) -> str:
    # Ensure environment variables are loaded
    token = (os.environ.get("BLOB_READ_WRITE_TOKEN") or "").strip()
    if not token:
        load_env_file()
        token = (os.environ.get("BLOB_READ_WRITE_TOKEN") or "").strip()
        
    if not token:
        raise HTTPException(
            status_code=400,
            detail="BLOB_READ_WRITE_TOKEN is not configured in backend .env file. Please add it to start uploading to Vercel Blob."
        )
    
    url = f"https://blob.vercel-storage.com/{filename}"
    headers = {
        "Authorization": f"Bearer {token}",
        "x-api-version": "7",
        "Content-Type": "video/mp4"
    }
    
    async def file_generator():
        await file.seek(0)
        while True:
            chunk = await file.read(1024 * 1024)  # 1MB chunk size
            if not chunk:
                break
            yield chunk

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            response = await client.put(url, content=file_generator(), headers=headers)
            if response.status_code != 200:
                raise HTTPException(
                    status_code=500,
                    detail=f"Vercel Blob API error ({response.status_code}): {response.text}"
                )
            data = response.json()
            return data["url"]
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Network error while transmitting to Vercel Blob: {exc}"
        )


@app.post("/upload", response_model=schemas.Video)
async def upload_video(
    background_tasks: BackgroundTasks, 
    file: UploadFile = File(...), 
    operator_id: UUID = Form(...),
    process_tags: bool = Form(True),
    process_ocr: bool = Form(True),
    process_semantic: bool = Form(True),
    process_zeroshot: str = Form("false"),
    process_pose: str = Form("false"),
    process_x3d: str = Form("false"),
    x3d_framerate: int = Form(15),
    rtdetr_framerate: int = Form(1),
    process_fire: str = Form("false"),
    process_violence: str = Form("false"),
    process_weapon: str = Form("false"),
    process_fall: str = Form("false"),
    process_pothole: str = Form("false"),
    filter_pothole_on_road: str = Form("false"),
    pothole_framerate: int = Form(1),
    process_sam3d: str = Form("false"),
    sam3d_framerate: int = Form(1),
    custom_confidence: float = Form(0.45),
    tracker_type: str = Form("bytetrack.yaml"),
    db: Session = Depends(get_db)
):
    if not file.filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only MP4 files are supported.")
    
    unique_filename = f"{uuid.uuid4()}_{file.filename}"
    
    # Stream the file directly to Vercel Blob
    blob_url = await upload_to_vercel_blob_stream(file, unique_filename)
        
    new_video = models.Video(
        filename=file.filename,
        filepath=blob_url,
        status="uploading",
        operator_id=operator_id,
        process_tags=process_tags,
        process_ocr=process_ocr,
        process_semantic=process_semantic,
        process_zeroshot=process_zeroshot.lower() == "true",
        process_pose=process_pose.lower() == "true",
        process_x3d=process_x3d.lower() == "true",
        x3d_framerate=x3d_framerate,
        rtdetr_framerate=rtdetr_framerate,
        process_fire=process_fire.lower() == "true",
        process_violence=process_violence.lower() == "true",
        process_weapon=process_weapon.lower() == "true",
        process_fall=process_fall.lower() == "true",
        process_pothole=process_pothole.lower() == "true",
        filter_pothole_on_road=filter_pothole_on_road.lower() == "true",
        pothole_framerate=pothole_framerate,
        process_sam3d=process_sam3d.lower() == "true",
        sam3d_framerate=sam3d_framerate,
        custom_confidence=custom_confidence,
        tracker_type=tracker_type
    )
    db.add(new_video)
    db.commit()
    db.refresh(new_video)
    
    background_tasks.add_task(process_video_task, new_video.id, blob_url)
    
    return new_video

@app.get("/debug_segformer")
def debug_segformer():
    import sys
    return {"sys.path": sys.path}

@app.post("/videos/{video_id}/reprocess")
def reprocess_video(
    video_id: UUID, 
    background_tasks: BackgroundTasks,
    process_tags: bool = Form(...),
    process_ocr: bool = Form(...),
    process_semantic: bool = Form(...),
    process_zeroshot: bool = Form(False),
    process_pose: bool = Form(False),
    process_x3d: bool = Form(False),
    x3d_framerate: int = Form(15),
    process_fire: bool = Form(False),
    process_violence: bool = Form(False),
    process_weapon: bool = Form(False),
    process_fall: bool = Form(False),
    process_pothole: bool = Form(False),
    filter_pothole_on_road: bool = Form(False),
    pothole_framerate: int = Form(1),
    process_sam3d: bool = Form(False),
    sam3d_framerate: int = Form(1),
    tracker_type: str = Form("bytetrack.yaml"),
    operator_id: UUID = Form(...),
    db: Session = Depends(get_db)
):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    video.process_tags = process_tags
    video.process_ocr = process_ocr
    video.process_semantic = process_semantic
    video.process_zeroshot = process_zeroshot
    video.process_pose = process_pose
    video.process_x3d = process_x3d
    video.x3d_framerate = x3d_framerate
    video.process_fire = process_fire
    video.process_violence = process_violence
    video.process_weapon = process_weapon
    video.process_fall = process_fall
    video.process_pothole = process_pothole
    video.filter_pothole_on_road = filter_pothole_on_road
    video.pothole_framerate = pothole_framerate
    video.process_sam3d = process_sam3d
    video.sam3d_framerate = sam3d_framerate
    video.tracker_type = tracker_type
    video.status = "processing"
    
    # Delete old data for the modules
    db.query(models.Detection).filter(
        models.Detection.video_id == video_id,
        models.Detection.operator_id == operator_id
    ).delete()
    db.query(models.LicencePlate).filter(models.LicencePlate.video_id == video_id).delete()
    db.query(models.SemanticCaption).filter(models.SemanticCaption.video_id == video_id).delete()
    db.query(models.SAM3DDetection).filter(models.SAM3DDetection.video_id == video_id).delete()
    if process_pose or process_x3d:
        db.query(models.ActionDetection).filter(models.ActionDetection.video_id == video_id).delete()
        
    db.commit()
    
    background_tasks.add_task(process_video_task, video.id, video.filepath)
    return {"message": "Reprocessing started"}

@app.get("/videos", response_model=list[schemas.Video])
def get_videos(operator_id: UUID = Query(...), skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    videos = db.query(models.Video).filter(models.Video.operator_id == operator_id).order_by(models.Video.created_at.desc()).offset(skip).limit(limit).all()
    return videos

@app.get("/videos/{video_id}", response_model=schemas.Video)
def get_video(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")
    return video

@app.get("/videos/{video_id}/detections", response_model=list[schemas.Detection])
def get_video_detections(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")
    detections = db.query(models.Detection).filter(models.Detection.video_id == video_id).order_by(models.Detection.timestamp_sec).all()
    return detections

@app.get("/videos/{video_id}/actions", response_model=list[schemas.ActionDetectionResponse])
def get_actions_for_video(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")

    actions = db.query(models.ActionDetection).filter(models.ActionDetection.video_id == video_id).order_by(models.ActionDetection.start_timestamp_sec).all()
    return actions

@app.get("/videos/{video_id}/sam3d", response_model=list[schemas.SAM3DDetectionResponse])
def get_video_sam3d(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")

    sam3d_records = db.query(models.SAM3DDetection).filter(models.SAM3DDetection.video_id == video_id).order_by(models.SAM3DDetection.timestamp_sec).all()
    return sam3d_records

@app.get("/videos/{video_id}/plates", response_model=list[schemas.LicencePlateResponse])
def get_video_plates(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")
    plates = db.query(models.LicencePlate).filter(models.LicencePlate.video_id == video_id).order_by(models.LicencePlate.timestamp_sec).all()
    results = []
    for p in plates:
        results.append(schemas.LicencePlateResponse(
            id=p.id,
            video_id=p.video_id,
            timestamp_sec=p.timestamp_sec,
            plate_number=p.plate_number,
            confidence=p.confidence,
            created_at=p.created_at,
            video_filename=p.video.filename if p.video else "Unknown",
            video_filepath=p.video.filepath if p.video else ""
        ))
    return results

@app.get("/videos/{video_id}/captions", response_model=list[schemas.FrameCaptionResponse])
def get_video_captions(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")
    embeddings = db.query(models.FrameEmbedding).filter(
        models.FrameEmbedding.video_id == video_id,
        models.FrameEmbedding.caption != None,
        models.FrameEmbedding.caption != ""
    ).order_by(models.FrameEmbedding.timestamp_sec).all()
    return [
        schemas.FrameCaptionResponse(
            id=r.id,
            video_id=r.video_id,
            timestamp_sec=r.timestamp_sec,
            caption=r.caption or "",
            created_at=r.created_at
        )
        for r in embeddings
    ]


@app.get("/videos/{video_id}/progress")
def get_video_progress(video_id: UUID):
    """Returns the live processing progress for a video (0-100)."""
    return {"progress_pct": processing_progress.get(video_id, 0)}

@app.post("/videos/{video_id}/cancel")
def cancel_video_processing(video_id: UUID, db: Session = Depends(get_db)):
    """Add a video_id to cancelled_tasks to abort processing gracefully."""
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    
    if video.status not in ["processing", "uploading"]:
        raise HTTPException(status_code=400, detail="Video is not currently processing or uploading")

    # Add to cancelled set
    cancelled_tasks.add(video_id)
    
    # Mark status as cancelled in database immediately so the frontend updates instantly
    video.status = "cancelled"
    db.commit()
    
    print(f"[API] Cancellation request registered for video ID {video_id}.")
    return {"message": "Processing cancellation initiated"}


@app.get("/search", response_model=list[dict])
def search_detections(object: str, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    detections = db.query(models.Detection).join(models.Video).filter(models.Detection.object_type.ilike(f"%{object}%")).filter(models.Video.operator_id == operator_id).order_by(models.Detection.timestamp_sec).all()
    
    results = []
    for d in detections:
        results.append({
            "video_id": d.video_id,
            "timestamp": d.timestamp_sec,
            "confidence": d.confidence,
            "object_type": d.object_type,
            "video_filename": d.video.filename if d.video else "Unknown"
        })
    return results

@app.get("/search/semantic")
def search_semantic(
    query: str = Query(..., min_length=1), 
    operator_id: UUID = Query(...),
    video_id: UUID = Query(None, description="Optional single video ID to search inside"),
    limit: int = Query(10, le=100), 
    threshold: float = Query(0.98, description="Maximum cosine distance (lower means stricter matching)"),
    db: Session = Depends(get_db)
):
    """Search frames by semantic meaning using SigLIP/BLIP vector embeddings."""
    try:
        from vector_search import vector_service
    except ImportError:
        raise HTTPException(status_code=501, detail="Vector search service not available")

    # Generate vector for text query
    try:
        query_vector = vector_service.get_text_embedding(query)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate text embedding: {e}")
    
    # Debug: log exact distances of top 5 closest frame embeddings to understand distribution
    try:
        from sqlalchemy import text
        debug_query = db.query(models.FrameEmbedding.id, models.FrameEmbedding.embedding.cosine_distance(query_vector).label("dist"))\
            .join(models.Video)
        if video_id is not None:
            debug_query = debug_query.filter(models.FrameEmbedding.video_id == video_id)
        else:
            debug_query = debug_query.filter(models.Video.operator_id == operator_id)
        debug_results = debug_query.order_by("dist").limit(5).all()
        print(f"[Semantic Search Debug] Query: '{query}' | Top 5 distances: {[round(r.dist, 4) for r in debug_results]}")
    except Exception as de:
        print(f"[Semantic Search Debug] Failed to log debug distances: {de}")

    # Query database selecting the model and calculating the cosine distance
    distance_expr = models.FrameEmbedding.embedding.cosine_distance(query_vector)
    query_base = db.query(models.FrameEmbedding, distance_expr.label("distance")).join(models.Video)
    
    if video_id is not None:
        query_base = query_base.filter(models.FrameEmbedding.video_id == video_id)
    else:
        query_base = query_base.filter(models.Video.operator_id == operator_id)
        
    results = query_base.filter(distance_expr < threshold)\
        .order_by(distance_expr)\
        .limit(limit)\
        .all()
        
    # Fallback to looser threshold of 0.98 if requested threshold was too strict and returned no results
    if not results and threshold < 0.98:
        print(f"[Semantic Search] No results under strict threshold {threshold}. Retrying with loose threshold 0.98...")
        query_base_fallback = db.query(models.FrameEmbedding, distance_expr.label("distance")).join(models.Video)
        if video_id is not None:
            query_base_fallback = query_base_fallback.filter(models.FrameEmbedding.video_id == video_id)
        else:
            query_base_fallback = query_base_fallback.filter(models.Video.operator_id == operator_id)
            
        results = query_base_fallback.filter(distance_expr < 0.98)\
            .order_by(distance_expr)\
            .limit(limit)\
            .all()
        
    # Scaled confidence calculation
    response_data = []
    for r, distance in results:
        similarity = 1.0 - float(distance)
        min_sim = 0.05
        max_sim = 0.15
        scaled_conf = 0.0
        if similarity > min_sim:
            scaled_conf = min(1.0, (similarity - min_sim) / (max_sim - min_sim))
            
        response_data.append({
            "id": r.id,
            "video_id": r.video_id,
            "timestamp": r.timestamp_sec,
            "caption": r.caption,
            "video_filename": r.video.filename if r.video else "Unknown",
            "video_filepath": r.video.filepath if r.video else "",
            "confidence": scaled_conf
        })
        
    return response_data

@app.get("/plates/search", response_model=list[schemas.LicencePlateResponse])
def search_plates(
    q: str = Query(..., min_length=1), 
    operator_id: UUID = Query(...), 
    video_id: UUID = Query(None, description="Optional video ID to search inside"),
    limit: int = Query(10, le=200), 
    db: Session = Depends(get_db)
):
    """Search licence plates by partial match. Returns up to `limit` results."""
    query_base = db.query(models.LicencePlate).join(models.Video)
    if video_id is not None:
        query_base = query_base.filter(models.LicencePlate.video_id == video_id)
    else:
        query_base = query_base.filter(models.Video.operator_id == operator_id)
        
    plates = (
        query_base.filter(models.LicencePlate.plate_number.ilike(f"%{q}%"))
        .order_by(models.LicencePlate.created_at.desc())
        .limit(limit)
        .all()
    )
    results = []
    for p in plates:
        results.append(schemas.LicencePlateResponse(
            id=p.id,
            video_id=p.video_id,
            timestamp_sec=p.timestamp_sec,
            plate_number=p.plate_number,
            confidence=p.confidence,
            created_at=p.created_at,
            video_filename=p.video.filename if p.video else "Unknown",
            video_filepath=p.video.filepath if p.video else ""
        ))
    return results

@app.get("/targets", response_model=list[schemas.TargetClassResponse])
def get_targets(db: Session = Depends(get_db)):
    return db.query(models.TargetClass).order_by(models.TargetClass.name).all()

@app.post("/targets", response_model=schemas.TargetClassResponse)
def create_target(payload: schemas.TargetClassCreate, db: Session = Depends(get_db)):
    target_name = payload.name.lower().strip()
    existing = db.query(models.TargetClass).filter(models.TargetClass.name == target_name).first()
    if existing:
        raise HTTPException(status_code=400, detail="Target class already exists")
    
    new_target = models.TargetClass(
        name=target_name,
        is_enabled=True
    )
    db.add(new_target)
    db.commit()
    db.refresh(new_target)
    return new_target

@app.post("/targets/bulk", response_model=dict)
def update_targets_bulk(payload: schemas.TargetClassBulkUpdate, db: Session = Depends(get_db)):
    db.query(models.TargetClass).filter(models.TargetClass.name.in_(payload.names)).update({"is_enabled": payload.is_enabled}, synchronize_session=False)
    db.commit()
    return {"message": f"Updated {len(payload.names)} targets"}

@app.patch("/targets/{target_name}", response_model=schemas.TargetClassResponse)
def update_target(target_name: str, payload: schemas.TargetClassUpdate, db: Session = Depends(get_db)):
    target = db.query(models.TargetClass).filter(models.TargetClass.name == target_name).first()
    if not target:
        raise HTTPException(status_code=404, detail="Target class not found")
    
    target.is_enabled = payload.is_enabled
    db.commit()
    db.refresh(target)
    return target

@app.delete("/targets/{target_name}")
def delete_target(target_name: str, db: Session = Depends(get_db)):
    target = db.query(models.TargetClass).filter(models.TargetClass.name == target_name).first()
    if not target:
        raise HTTPException(status_code=404, detail="Target class not found")
    
    db.delete(target)
    db.commit()
    return {"message": "Target class deleted successfully"}

@app.delete("/videos/{video_id}")
def delete_video(video_id: UUID, operator_id: UUID = Query(...), db: Session = Depends(get_db)):
    video = db.query(models.Video).filter(models.Video.id == video_id).first()
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")
    if video.operator_id != operator_id:
        raise HTTPException(status_code=403, detail="Access denied")

    # Delete the physical file from disk
    if os.path.exists(video.filepath):
        try:
            os.remove(video.filepath)
        except Exception as e:
            print(f"Failed to delete file {video.filepath}: {e}")

    # Delete all child records that don't have ORM cascade set up
    db.query(models.FrameEmbedding).filter(models.FrameEmbedding.video_id == video_id).delete()
    db.query(models.LicencePlate).filter(models.LicencePlate.video_id == video_id).delete()
    # Detections cascade via ORM (cascade="all, delete-orphan") but delete explicitly to be safe
    db.query(models.Detection).filter(models.Detection.video_id == video_id).delete()

    db.delete(video)
    db.commit()
    return {"message": "Video permanently deleted"}

# ── Camera Stream Endpoints ───────────────────────────────────────────────────

from fastapi.responses import StreamingResponse
from stream_processor import stream_manager

@app.get("/api/streams", response_model=list[schemas.CameraStream])
def list_streams(db: Session = Depends(get_db)):
    return db.query(models.CameraStream).all()

@app.post("/api/streams", response_model=schemas.CameraStream)
def create_stream(payload: schemas.CameraStreamCreate, db: Session = Depends(get_db)):
    new_stream = models.CameraStream(
        name=payload.name,
        url=payload.url,
        status="stopped",
        process_tags=payload.process_tags,
        process_ocr=payload.process_ocr,
        process_semantic=payload.process_semantic,
        process_zeroshot=payload.process_zeroshot,
        process_pose=payload.process_pose,
        process_x3d=payload.process_x3d,
        x3d_framerate=payload.x3d_framerate,
        rtdetr_framerate=payload.rtdetr_framerate,
        process_fire=payload.process_fire,
        process_violence=payload.process_violence,
        process_weapon=payload.process_weapon,
        process_fall=payload.process_fall,
        process_pothole=payload.process_pothole,
        filter_pothole_on_road=payload.filter_pothole_on_road,
        pothole_framerate=payload.pothole_framerate,
        custom_confidence=payload.custom_confidence,
        tracker_type=payload.tracker_type,
        operator_id=payload.operator_id
    )
    db.add(new_stream)
    db.commit()
    db.refresh(new_stream)
    return new_stream

@app.get("/api/streams/{stream_id}", response_model=schemas.CameraStream)
def get_stream(stream_id: UUID, db: Session = Depends(get_db)):
    stream = db.query(models.CameraStream).filter(models.CameraStream.id == stream_id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found")
    return stream

@app.post("/api/streams/{stream_id}/start")
def start_stream_analysis(stream_id: UUID, db: Session = Depends(get_db)):
    stream = db.query(models.CameraStream).filter(models.CameraStream.id == stream_id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found")
    
    options = {
        "process_tags": stream.process_tags,
        "process_ocr": stream.process_ocr,
        "process_semantic": stream.process_semantic,
        "process_zeroshot": stream.process_zeroshot,
        "process_pose": stream.process_pose,
        "process_x3d": stream.process_x3d,
        "process_fire": stream.process_fire,
        "process_violence": stream.process_violence,
        "process_weapon": stream.process_weapon,
        "process_fall": stream.process_fall,
        "process_pothole": stream.process_pothole,
    }
    
    started = stream_manager.start_stream(str(stream_id), stream.url, options)
    if not started:
        raise HTTPException(status_code=500, detail="Failed to initialize camera connection")
    
    stream.status = "running"
    db.commit()
    return {"message": "Analysis started successfully", "status": "running"}

@app.post("/api/streams/{stream_id}/stop")
def stop_stream_analysis(stream_id: UUID, db: Session = Depends(get_db)):
    stream = db.query(models.CameraStream).filter(models.CameraStream.id == stream_id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found")
    
    stream_manager.stop_stream(str(stream_id))
    stream.status = "stopped"
    db.commit()
    return {"message": "Analysis stopped successfully", "status": "stopped"}

@app.delete("/api/streams/{stream_id}")
def delete_stream(stream_id: UUID, db: Session = Depends(get_db)):
    stream = db.query(models.CameraStream).filter(models.CameraStream.id == stream_id).first()
    if not stream:
        raise HTTPException(status_code=404, detail="Stream not found")
    
    stream_manager.stop_stream(str(stream_id))
    
    db.query(models.Detection).filter(models.Detection.camera_stream_id == stream_id).delete()
    db.query(models.ActionDetection).filter(models.ActionDetection.camera_stream_id == stream_id).delete()
    db.query(models.LicencePlate).filter(models.LicencePlate.camera_stream_id == stream_id).delete()
    db.query(models.FrameEmbedding).filter(models.FrameEmbedding.camera_stream_id == stream_id).delete()
    
    db.delete(stream)
    db.commit()
    return {"message": "Stream permanently deleted"}

@app.get("/api/streams/{stream_id}/feed")
def get_stream_feed(stream_id: UUID):
    feed_gen = stream_manager.get_feed(str(stream_id))
    if not feed_gen:
        raise HTTPException(status_code=404, detail="Active stream feed not found. Make sure stream is started/running.")
    
    return StreamingResponse(
        feed_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/api/streams/{stream_id}/detections", response_model=list[schemas.Detection])
def get_stream_detections(stream_id: UUID, db: Session = Depends(get_db)):
    return db.query(models.Detection)\
             .filter(models.Detection.camera_stream_id == stream_id)\
             .order_by(models.Detection.created_at.desc())\
             .limit(100)\
             .all()

@app.get("/api/streams/{stream_id}/captions")
def get_stream_captions(stream_id: UUID, db: Session = Depends(get_db)):
    embeddings = db.query(models.FrameEmbedding).filter(
        models.FrameEmbedding.camera_stream_id == stream_id,
        models.FrameEmbedding.caption != None,
        models.FrameEmbedding.caption != ""
    ).order_by(models.FrameEmbedding.created_at.desc()).limit(100).all()
    
    return [
        {
            "id": r.id,
            "timestamp_sec": r.timestamp_sec,
            "caption": r.caption or "",
            "created_at": r.created_at
        }
        for r in embeddings
    ]

@app.get("/api/streams/{stream_id}/actions", response_model=list[schemas.ActionDetectionResponse])
def get_stream_actions(stream_id: UUID, db: Session = Depends(get_db)):
    return db.query(models.ActionDetection)\
             .filter(models.ActionDetection.camera_stream_id == stream_id)\
             .order_by(models.ActionDetection.created_at.desc())\
             .limit(100)\
             .all()

@app.get("/api/rules", response_model=list[schemas.CustomRuleResponse])
def get_custom_rules(db: Session = Depends(get_db)):
    return db.query(models.CustomRule).order_by(models.CustomRule.created_at.desc()).all()

@app.post("/api/rules", response_model=schemas.CustomRuleResponse)
def create_custom_rule(payload: schemas.CustomRuleCreate, db: Session = Depends(get_db)):
    new_rule = models.CustomRule(
        name=payload.name,
        description=payload.description,
        logical_operator=payload.logical_operator,
        conditions_json=payload.conditions_json,
        is_enabled=payload.is_enabled
    )
    db.add(new_rule)
    db.commit()
    db.refresh(new_rule)
    return new_rule

@app.put("/api/rules/{rule_id}", response_model=schemas.CustomRuleResponse)
def update_custom_rule(rule_id: UUID, payload: schemas.CustomRuleCreate, db: Session = Depends(get_db)):
    rule = db.query(models.CustomRule).filter(models.CustomRule.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Custom rule not found")
    rule.name = payload.name
    rule.description = payload.description
    rule.logical_operator = payload.logical_operator
    rule.conditions_json = payload.conditions_json
    rule.is_enabled = payload.is_enabled
    db.commit()
    db.refresh(rule)
    return rule

@app.delete("/api/rules/{rule_id}")
def delete_custom_rule(rule_id: UUID, db: Session = Depends(get_db)):
    rule = db.query(models.CustomRule).filter(models.CustomRule.id == rule_id).first()
    if not rule:
        raise HTTPException(status_code=404, detail="Custom rule not found")
    db.delete(rule)
    db.commit()
    return {"status": "success", "message": "Custom rule deleted successfully"}



