import os
from sqlalchemy import create_engine, text

DATABASE_URL = os.environ.get('DATABASE_URL', 'postgresql://postgres:Admin%40123@localhost:5432/footage_auto_tagging')
engine = create_engine(DATABASE_URL)
with engine.connect() as conn:
    res = conn.execute(text("SELECT object_type, count(1) FROM detections WHERE video_id = '294c2d44-2f04-4f61-b8de-1e8860877649' GROUP BY object_type")).fetchall()
    print("Detections:", res)
