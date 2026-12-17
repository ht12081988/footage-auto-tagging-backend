from database import engine, Base
import models
from sqlalchemy import text

print("Creating new tables if not existing...")
Base.metadata.create_all(bind=engine)

print("Adding columns to videos and camera_streams...")
with engine.connect() as conn:
    # Videos table columns
    try:
        conn.execute(text('ALTER TABLE videos ADD COLUMN IF NOT EXISTS process_sam3d BOOLEAN DEFAULT FALSE;'))
        conn.execute(text('ALTER TABLE videos ADD COLUMN IF NOT EXISTS sam3d_framerate INTEGER DEFAULT 1;'))
        conn.commit()
        print('Successfully updated videos table.')
    except Exception as e:
        print(f"Videos migration error/notice: {e}")

    # Camera streams table columns
    try:
        conn.execute(text('ALTER TABLE camera_streams ADD COLUMN IF NOT EXISTS process_sam3d BOOLEAN DEFAULT FALSE;'))
        conn.execute(text('ALTER TABLE camera_streams ADD COLUMN IF NOT EXISTS sam3d_framerate INTEGER DEFAULT 1;'))
        conn.commit()
        print('Successfully updated camera_streams table.')
    except Exception as e:
        print(f"CameraStreams migration error/notice: {e}")

print("Migration completed!")
