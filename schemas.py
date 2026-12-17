from pydantic import BaseModel, EmailStr
from typing import List, Optional
from datetime import datetime
from typing import Any
from uuid import UUID


# ── Operator / Auth schemas ────────────────────────────────────────────────────

class OperatorCreate(BaseModel):
    email: EmailStr
    password: str
    full_name: Optional[str] = ""
    role: Optional[str] = "operator"
    min_confidence: Optional[float] = 0.45

class OperatorLogin(BaseModel):
    email: str
    password: str

class TargetClassCreate(BaseModel):
    name: str

class TargetClassUpdate(BaseModel):
    is_enabled: bool

class TargetClassBulkUpdate(BaseModel):
    names: list[str]
    is_enabled: bool

class TargetClassResponse(BaseModel):
    id: UUID
    name: str
    is_enabled: bool
    created_at: datetime

    class Config:
        from_attributes = True

class OperatorResponse(BaseModel):
    id: UUID
    email: str
    full_name: str
    role: str
    ai_model: Optional[str] = "yolov8n.pt"
    min_confidence: Optional[float] = 0.45
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True

class LoginResponse(BaseModel):
    message: str
    operator: OperatorResponse

class DetectionBase(BaseModel):
    timestamp_sec: float
    object_type: str
    confidence: float
    bbox_json: Any
    track_id: Optional[int] = None
    bbox_center_x: Optional[float] = None
    bbox_center_y: Optional[float] = None
    bbox_width: Optional[float] = None
    bbox_height: Optional[float] = None
    segmentation_json: Optional[Any] = None
    keypoints_json: Optional[Any] = None
    severity: Optional[str] = None

class Detection(DetectionBase):
    id: UUID
    video_id: Optional[UUID] = None
    camera_stream_id: Optional[UUID] = None
    created_at: datetime

    class Config:
        from_attributes = True

class VideoBase(BaseModel):
    filename: str
    operator_id: Optional[UUID] = None

class Video(VideoBase):
    id: UUID
    filename: str
    filepath: str
    duration: float
    status: str
    process_tags: bool
    process_ocr: bool
    process_semantic: bool
    process_zeroshot: bool = False
    process_pose: bool = False
    process_x3d: bool = False
    process_fire: bool = False
    process_violence: bool = False
    process_weapon: bool = False
    process_fall: bool = False
    process_pothole: bool = False
    filter_pothole_on_road: bool = False
    pothole_framerate: Optional[int] = 1
    process_sam3d: bool = False
    sam3d_framerate: Optional[int] = 1
    custom_confidence: Optional[float] = None
    rtdetr_framerate: Optional[int] = 1
    tracker_type: str
    processing_time_sec: float
    created_at: datetime
    operator_id: Optional[UUID] = None
    detections: List[Detection] = []

    class Config:
        from_attributes = True

class LicencePlateResponse(BaseModel):
    id: UUID
    video_id: Optional[UUID] = None
    camera_stream_id: Optional[UUID] = None
    timestamp_sec: float
    plate_number: str
    confidence: Optional[float] = None
    created_at: datetime
    video_filename: Optional[str] = None
    video_filepath: Optional[str] = None

    class Config:
        from_attributes = True

class FrameCaptionResponse(BaseModel):
    id: UUID
    video_id: Optional[UUID] = None
    camera_stream_id: Optional[UUID] = None
    timestamp_sec: float
    caption: str
    created_at: datetime

    class Config:
        from_attributes = True

class ActionDetectionResponse(BaseModel):
    id: UUID
    video_id: Optional[UUID] = None
    camera_stream_id: Optional[UUID] = None
    track_id: int
    start_timestamp_sec: float
    end_timestamp_sec: float
    action_class: str
    confidence: float
    created_at: datetime

    class Config:
        from_attributes = True

class SAM3DDetectionResponse(BaseModel):
    id: UUID
    video_id: Optional[UUID] = None
    camera_stream_id: Optional[UUID] = None
    track_id: int
    timestamp_sec: float
    confidence: float
    keypoints_3d: Any
    keypoints_2d_proj: Optional[Any] = None
    camera_translation: Optional[Any] = None
    mesh_vertices: Optional[Any] = None
    mesh_faces: Optional[Any] = None
    joint_angles: Optional[Any] = None
    created_at: datetime

    class Config:
        from_attributes = True

# ── Camera Stream schemas ──────────────────────────────────────────────────────

class CameraStreamCreate(BaseModel):
    name: str
    url: str
    operator_id: UUID
    process_tags: Optional[bool] = True
    process_ocr: Optional[bool] = True
    process_semantic: Optional[bool] = True
    process_zeroshot: Optional[bool] = False
    process_pose: Optional[bool] = False
    process_x3d: Optional[bool] = False
    x3d_framerate: Optional[int] = 15
    rtdetr_framerate: Optional[int] = 1
    process_fire: Optional[bool] = False
    process_violence: Optional[bool] = False
    process_weapon: Optional[bool] = False
    process_fall: Optional[bool] = False
    process_pothole: Optional[bool] = False
    filter_pothole_on_road: Optional[bool] = False
    pothole_framerate: Optional[int] = 1
    process_sam3d: Optional[bool] = False
    sam3d_framerate: Optional[int] = 1
    custom_confidence: Optional[float] = 0.45
    tracker_type: Optional[str] = "bytetrack.yaml"

class CameraStream(BaseModel):
    id: UUID
    name: str
    url: str
    status: str
    process_tags: bool
    process_ocr: bool
    process_semantic: bool
    process_zeroshot: bool
    process_pose: bool
    process_x3d: bool
    x3d_framerate: int
    rtdetr_framerate: int
    process_fire: bool
    process_violence: bool
    process_weapon: bool
    process_fall: bool
    process_pothole: bool
    filter_pothole_on_road: bool
    pothole_framerate: int
    process_sam3d: bool = False
    sam3d_framerate: int = 1
    custom_confidence: Optional[float]
    tracker_type: str
    created_at: datetime
    operator_id: Optional[UUID] = None

    class Config:
        from_attributes = True

class CustomRuleCreate(BaseModel):
    name: str
    description: Optional[str] = ""
    logical_operator: Optional[str] = "AND"
    conditions_json: List[dict]
    is_enabled: Optional[bool] = True

class CustomRuleResponse(BaseModel):
    id: UUID
    name: str
    description: str
    logical_operator: str
    conditions_json: List[dict]
    is_enabled: bool
    created_at: datetime

    class Config:
        from_attributes = True


