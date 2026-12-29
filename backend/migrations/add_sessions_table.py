"""
Migration: Add sessions table and update chat_history session_id FK
Run with: uv run python migrations/add_sessions_table.py
"""
import asyncio
import asyncpg

DATABASE_URL = "postgresql://user_v2:password_v2@localhost:5433/self_rag_v2"

async def migrate():
    conn = await asyncpg.connect(DATABASE_URL)
    try:
        print("Creating sessions table...")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id VARCHAR PRIMARY KEY,
                dataset_id INTEGER REFERENCES datasets(id) ON DELETE CASCADE,
                rolling_summary TEXT,
                entity_register TEXT DEFAULT '{}',
                turn_count INTEGER DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            );
        """)

        print("Adding session_id FK to chat_history...")
        # Drop old plain session_id column constraint if any, add FK
        await conn.execute("""
            ALTER TABLE chat_history
                ALTER COLUMN session_id TYPE VARCHAR;
        """)

        print("Clearing orphaned session_ids in chat_history...")
        await conn.execute("""
            UPDATE chat_history
            SET session_id = NULL
            WHERE session_id IS NOT NULL
              AND session_id NOT IN (SELECT id FROM sessions);
        """)

        # Add FK only if it doesn't exist yet
        fk_exists = await conn.fetchval("""
            SELECT COUNT(*) FROM information_schema.table_constraints
            WHERE constraint_name = 'chat_history_session_id_fkey'
              AND table_name = 'chat_history';
        """)
        if not fk_exists:
            await conn.execute("""
                ALTER TABLE chat_history
                    ADD CONSTRAINT chat_history_session_id_fkey
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE;
            """)
            print("FK added.")
        else:
            print("FK already exists, skipping.")

        print("Migration complete!")
    finally:
        await conn.close()

if __name__ == "__main__":
    asyncio.run(migrate())
