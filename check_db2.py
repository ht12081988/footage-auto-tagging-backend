from sqlalchemy import create_engine, text
try:
    engine = create_engine("postgresql://postgres:Admin%40123@localhost:5432/footage_auto_tagging")
    with engine.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM detections WHERE object_type = 'Road Boundary'"))
        print("Road boundaries:", result.fetchone()[0])
        
        result2 = conn.execute(text("SELECT id, object_type, timestamp_sec FROM detections ORDER BY timestamp_sec DESC LIMIT 5"))
        for r in result2:
            print(r)
except Exception as e:
    print(e)
