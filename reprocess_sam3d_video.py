import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import SessionLocal
import models
from video_processing import process_video_task

def reprocess_sam3d():
    db = SessionLocal()
    try:
        video = db.query(models.Video).order_by(models.Video.created_at.desc()).first()
        if not video:
            print("No video found.")
            return

        print(f"Reprocessing {video.filename} (ID: {video.id}) with SAM 3D Dynamic tracking...")
        
        # Clear old SAM3D detections
        db.query(models.SAM3DDetection).filter(models.SAM3DDetection.video_id == video.id).delete()
        
        video.process_sam3d = True
        video.sam3d_framerate = 5
        video.status = "processing"
        db.commit()

        process_video_task(video.id, video.filepath)
        print("Reprocessing complete! SAM 3D dynamic poses successfully extracted.")
    except Exception as e:
        print(f"Error during reprocessing: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    reprocess_sam3d()
