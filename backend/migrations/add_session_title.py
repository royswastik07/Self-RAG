"""
Migration: Add title column to sessions table
Run with: uv run python migrations/add_session_title.py
"""
import asyncio
import asyncpg

DATABASE_URL = "postgresql://user_v2:password_v2@localhost:5433/self_rag_v2"

async def migrate():
    conn = await asyncpg.connect(DATABASE_URL)
    try:
        print("Checking if title column exists in sessions...")
        column_exists = await conn.fetchval("""
            SELECT COUNT(*) FROM information_schema.columns
            WHERE table_name = 'sessions' AND column_name = 'title';
        """)
        if not column_exists:
            print("Adding title column to sessions...")
            await conn.execute("""
                ALTER TABLE sessions ADD COLUMN title VARCHAR DEFAULT 'New Conversation';
            """)
            print("Title column added successfully.")
        else:
            print("Title column already exists.")
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(migrate())
