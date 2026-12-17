import uuid
from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, JSON, Boolean
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
import datetime
from pgvector.sqlalchemy import Vector
from database import Base


class Operator(Base):
    __tablename__ = "operators"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    full_name = Column(String, default="")
    role = Column(String, default="operator")   # operator | admin
    ai_model = Column(String, default="yolov8n.pt") # Assigned AI Model (e.g. yolov8n.pt, rtdetr-l.pt)
    min_confidence = Column(Float, default=0.45)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class Video(Base):
    __tablename__ = "videos"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    filename = Column(String, index=True)
    filepath = Column(String)
    duration = Column(Float, default=0.0)
    status = Column(String, default="uploading") # uploading, processing, completed, failed
    process_tags = Column(Boolean, default=True)
    process_ocr = Column(Boolean, default=True)
    process_semantic = Column(Boolean, default=True)
    process_zeroshot = Column(Boolean, default=False)
    process_pose = Column(Boolean, default=False)
    process_x3d = Column(Boolean, default=False)
    x3d_framerate = Column(Integer, default=15)
    rtdetr_framerate = Column(Integer, default=1)
    process_fire = Column(Boolean, default=False)
    process_violence = Column(Boolean, default=False)
    process_weapon = Column(Boolean, default=False)
    process_fall = Column(Boolean, default=False)
    process_pothole = Column(Boolean, default=False)
    filter_pothole_on_road = Column(Boolean, default=False)
    pothole_framerate = Column(Integer, default=1)
    process_sam3d = Column(Boolean, default=False)
    sam3d_framerate = Column(Integer, default=1)
    custom_confidence = Column(Float, nullable=True)
    tracker_type = Column(String, default="bytetrack.yaml")
    processing_time_sec = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    operator_id = Column(UUID(as_uuid=True), ForeignKey("operators.id"), nullable=True)

    detections = relationship("Detection", back_populates="video", cascade="all, delete-orphan")
    actions = relationship("ActionDetection", back_populates="video", cascade="all, delete-orphan")
    sam3d_detections = relationship("SAM3DDetection", back_populates="video", cascade="all, delete-orphan")

class Detection(Base):
    __tablename__ = "detections"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id"), nullable=True)
    camera_stream_id = Column(UUID(as_uuid=True), ForeignKey("camera_streams.id"), nullable=True)
    track_id = Column(Integer, nullable=True, index=True)
    timestamp_sec = Column(Float)
    object_type = Column(String, index=True)
    confidence = Column(Float)
    bbox_json = Column(JSON)
    bbox_center_x = Column(Float, nullable=True)
    bbox_center_y = Column(Float, nullable=True)
    bbox_width = Column(Float, nullable=True)
    bbox_height = Column(Float, nullable=True)
    segmentation_json = Column(JSON, nullable=True)  # Store normalized polygon points: [[x1, y1], [x2, y2], ...]
    keypoints_json = Column(JSON, nullable=True)     # Store 133 RTMPose keypoints: [[x, y, conf], ...]
    severity = Column(String, nullable=True)         # Severity classification (e.g. Low, Medium, High)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    video = relationship("Video", back_populates="detections")
    camera_stream = relationship("CameraStream", back_populates="detections")

class TargetClass(Base):
    __tablename__ = "target_classes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    is_enabled = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class LicencePlate(Base):
    __tablename__ = "licence_plates"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id"), nullable=True)
    camera_stream_id = Column(UUID(as_uuid=True), ForeignKey("camera_streams.id"), nullable=True)
    detection_id = Column(UUID(as_uuid=True), ForeignKey("detections.id"), nullable=True)
    timestamp_sec = Column(Float, nullable=False)
    plate_number = Column(String(20), nullable=False, index=True)
    confidence = Column(Float)
    bbox_json = Column(JSON)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    video = relationship("Video")
    camera_stream = relationship("CameraStream")

class FrameEmbedding(Base):
    __tablename__ = "frame_embeddings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id"), nullable=True)
    camera_stream_id = Column(UUID(as_uuid=True), ForeignKey("camera_streams.id"), nullable=True)
    timestamp_sec = Column(Float, nullable=False)
    embedding = Column(Vector(768), nullable=False)  # SigLIP features are 768
    caption = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    video = relationship("Video")
    camera_stream = relationship("CameraStream")

class ActionDetection(Base):
    __tablename__ = "action_detections"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id"), nullable=True)
    camera_stream_id = Column(UUID(as_uuid=True), ForeignKey("camera_streams.id"), nullable=True)
    track_id = Column(Integer, index=True, nullable=False)
    start_timestamp_sec = Column(Float, nullable=False)
    end_timestamp_sec = Column(Float, nullable=False)
    action_class = Column(String, index=True, nullable=False)
    confidence = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    video = relationship("Video")
    camera_stream = relationship("CameraStream")

class CameraStream(Base):
    __tablename__ = "camera_streams"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String, index=True, nullable=False)
    url = Column(String, nullable=False)
    status = Column(String, default="stopped") # stopped, running, error
    process_tags = Column(Boolean, default=True)
    process_ocr = Column(Boolean, default=True)
    process_semantic = Column(Boolean, default=True)
    process_zeroshot = Column(Boolean, default=False)
    process_pose = Column(Boolean, default=False)
    process_x3d = Column(Boolean, default=False)
    x3d_framerate = Column(Integer, default=15)
    rtdetr_framerate = Column(Integer, default=1)
    process_fire = Column(Boolean, default=False)
    process_violence = Column(Boolean, default=False)
    process_weapon = Column(Boolean, default=False)
    process_fall = Column(Boolean, default=False)
    process_pothole = Column(Boolean, default=False)
    filter_pothole_on_road = Column(Boolean, default=False)
    pothole_framerate = Column(Integer, default=1)
    process_sam3d = Column(Boolean, default=False)
    sam3d_framerate = Column(Integer, default=1)
    custom_confidence = Column(Float, nullable=True)
    tracker_type = Column(String, default="bytetrack.yaml")
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    operator_id = Column(UUID(as_uuid=True), ForeignKey("operators.id"), nullable=True)

    detections = relationship("Detection", back_populates="camera_stream", cascade="all, delete-orphan")

class SAM3DDetection(Base):
    __tablename__ = "sam3d_detections"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    video_id = Column(UUID(as_uuid=True), ForeignKey("videos.id"), nullable=True)
    camera_stream_id = Column(UUID(as_uuid=True), ForeignKey("camera_streams.id"), nullable=True)
    track_id = Column(Integer, index=True, nullable=False)
    timestamp_sec = Column(Float, nullable=False, index=True)
    confidence = Column(Float, default=1.0)
    keypoints_3d = Column(JSON, nullable=False)        # 70 3D joints: [[x, y, z, conf], ...]
    keypoints_2d_proj = Column(JSON, nullable=True)   # 2D projected coordinates: [[x_norm, y_norm], ...]
    camera_translation = Column(JSON, nullable=True)  # [tx, ty, tz]
    mesh_vertices = Column(JSON, nullable=True)       # Sampled surface vertices [[x,y,z], ...]
    mesh_faces = Column(JSON, nullable=True)          # Triangle face indices [[v1, v2, v3], ...]
    joint_angles = Column(JSON, nullable=True)        # {torso_angle: float, left_knee: float, right_knee: float, ...}
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    video = relationship("Video", back_populates="sam3d_detections")
    camera_stream = relationship("CameraStream")

class CustomRule(Base):
    __tablename__ = "custom_rules"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    name = Column(String, index=True, nullable=False)
    description = Column(String, default="")
    logical_operator = Column(String, default="AND") # AND | OR
    conditions_json = Column(JSON, nullable=False) # list of {metric: str, operator: str, value: float}
    is_enabled = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

