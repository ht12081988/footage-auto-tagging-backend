import os
from sqlalchemy import create_engine, text
import models
from database import engine

def run():
    print("Initializing camera_streams table if it doesn't exist...")
    models.Base.metadata.create_all(bind=engine)
    
    print("Connecting to PostgreSQL database for table alterations...")
    with engine.connect() as conn:
        # Update detections
        try:
            conn.execute(text("ALTER TABLE detections ADD COLUMN camera_stream_id UUID REFERENCES camera_streams(id);"))
            conn.commit()
            print("Added camera_stream_id to detections.")
        except Exception as e:
            if "already exists" in str(e).lower():
                print("camera_stream_id already exists in detections. Skipping.")
            else:
                print(f"Error updating detections: {e}")

        # Update licence_plates
        try:
            conn.execute(text("ALTER TABLE licence_plates ADD COLUMN camera_stream_id UUID REFERENCES camera_streams(id);"))
            conn.execute(text("ALTER TABLE licence_plates ALTER COLUMN video_id DROP NOT NULL;"))
            conn.commit()
            print("Updated licence_plates.")
        except Exception as e:
            if "already exists" in str(e).lower():
                print("camera_stream_id already exists in licence_plates. Skipping.")
            else:
                print(f"Error updating licence_plates: {e}")

        # Update frame_embeddings
        try:
            conn.execute(text("ALTER TABLE frame_embeddings ADD COLUMN camera_stream_id UUID REFERENCES camera_streams(id);"))
            conn.execute(text("ALTER TABLE frame_embeddings ALTER COLUMN video_id DROP NOT NULL;"))
            conn.commit()
            print("Updated frame_embeddings.")
        except Exception as e:
            if "already exists" in str(e).lower():
                print("camera_stream_id already exists in frame_embeddings. Skipping.")
            else:
                print(f"Error updating frame_embeddings: {e}")

        # Update action_detections
        try:
            conn.execute(text("ALTER TABLE action_detections ADD COLUMN camera_stream_id UUID REFERENCES camera_streams(id);"))
            conn.execute(text("ALTER TABLE action_detections ALTER COLUMN video_id DROP NOT NULL;"))
            conn.commit()
            print("Updated action_detections.")
        except Exception as e:
            if "already exists" in str(e).lower():
                print("camera_stream_id already exists in action_detections. Skipping.")
            else:
                print(f"Error updating action_detections: {e}")

if __name__ == "__main__":
    run()
