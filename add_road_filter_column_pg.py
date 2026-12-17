from sqlalchemy import create_engine, text
from database import DATABASE_URL

engine = create_engine(DATABASE_URL)
with engine.connect() as conn:
    try:
        conn.execute(text("ALTER TABLE videos ADD COLUMN filter_pothole_on_road BOOLEAN DEFAULT FALSE"))
        conn.commit()
        print("Successfully added filter_pothole_on_road to videos table.")
    except Exception as e:
        if "already exists" in str(e).lower():
            print("Column already exists.")
        else:
            print(f"Error: {e}")
