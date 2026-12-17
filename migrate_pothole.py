from database import engine
from sqlalchemy import text

with engine.connect() as conn:
    try:
        conn.execute(text('ALTER TABLE videos ADD COLUMN pothole_framerate INTEGER DEFAULT 1;'))
        conn.commit()
        print('Successfully added pothole_framerate to database.')
    except Exception as e:
        print(f"Migration error (might already exist): {e}")
