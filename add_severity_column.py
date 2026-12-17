import os
from sqlalchemy import create_engine, text

DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:Admin%40123@localhost:5432/footage_auto_tagging"
)

def run():
    print("Connecting to PostgreSQL database...")
    engine = create_engine(DATABASE_URL)
    
    with engine.connect() as conn:
        try:
            conn.execute(text("ALTER TABLE detections ADD COLUMN severity VARCHAR;"))
            conn.commit()
            print("Successfully added 'severity' column to 'detections' table.")
        except Exception as e:
            if "already exists" in str(e).lower():
                print("Column 'severity' already exists. Skipping.")
            else:
                print(f"Error adding column: {e}")

if __name__ == "__main__":
    run()
