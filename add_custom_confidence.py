import os
from sqlalchemy import create_engine, text

def main():
    DATABASE_URL = os.environ.get(
        "DATABASE_URL", 
        "postgresql://postgres:postgres@localhost:5432/footage_auto_tagging"
    )
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        try:
            conn.execute(text("ALTER TABLE videos ADD COLUMN custom_confidence FLOAT;"))
            conn.commit()
            print("Successfully added custom_confidence column")
        except Exception as e:
            print(f"Error adding custom_confidence column: {e}")

if __name__ == "__main__":
    main()
