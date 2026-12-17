import sys
import os

# Add backend directory to sys path so imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import SessionLocal
import models
from video_processing import process_video_task

def reprocess_latest_video():
    db = SessionLocal()
    try:
        # Get latest video
        video = db.query(models.Video).order_by(models.Video.created_at.desc()).first()
        if not video:
            print("No video found to reprocess.")
            return

        print(f"Found latest video: {video.filename} (ID: {video.id})")
        
        # Clear old detections
        print("Clearing old action detections...")
        deleted_count = db.query(models.ActionDetection).filter(models.ActionDetection.video_id == video.id).delete()
        print(f"Deleted {deleted_count} old action records.")
        
        # Ensure process_pose is True
        video.process_pose = True
        video.status = "processing"
        db.commit()

        # Run process_video_task synchronously so it updates the DB immediately
        print("Starting re-processing with the NEW Action Model...")
        process_video_task(video.id, video.filepath)
        print("Done! The database has been updated with the new squat logic.")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        db.close()

if __name__ == "__main__":
    reprocess_latest_video()
