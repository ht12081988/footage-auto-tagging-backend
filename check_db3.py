from sqlalchemy import create_engine, text
engine = create_engine('postgresql://postgres:Admin%40123@localhost:5432/footage_auto_tagging')
with engine.connect() as conn:
    print(conn.execute(text("SELECT filepath FROM videos WHERE id = '66fc792c-ac86-43cc-acd8-0a2311a896e2'")).fetchall())
