from sqlalchemy import create_engine
import pandas as pd

engine = create_engine("postgresql://postgres:postgres@localhost:5432/vigilant_dev")
df = pd.read_sql("SELECT id, video_id, timestamp_sec, object_type, LENGTH(segmentation_json) as seg_len FROM detections WHERE object_type = 'Road Boundary' LIMIT 10;", engine)
print(df)
