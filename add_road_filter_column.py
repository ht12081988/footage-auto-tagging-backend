import sqlite3

try:
    conn = sqlite3.connect("app.db")
    cursor = conn.cursor()
    cursor.execute("ALTER TABLE videos ADD COLUMN filter_pothole_on_road BOOLEAN DEFAULT FALSE")
    conn.commit()
    conn.close()
    print("Successfully added filter_pothole_on_road to videos table.")
except sqlite3.OperationalError as e:
    if "duplicate column name" in str(e):
        print("Column already exists.")
    else:
        print(f"Error: {e}")
