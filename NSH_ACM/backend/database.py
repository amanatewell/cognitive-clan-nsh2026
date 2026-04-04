# Backend/database.py — aiosqlite async database
from __future__ import annotations

import aiosqlite
import structlog

log = structlog.get_logger()

DB_PATH = 'acm_data.db'


async def init_db() -> None:
    """Create tables if they don't exist."""
    async with aiosqlite.connect(DB_PATH) as db:
        # Enable Write-Ahead Logging so checkpoint writes don't block API telemetry reads
        await db.execute('PRAGMA journal_mode=WAL;')
        await db.execute('PRAGMA synchronous=NORMAL;')
        await db.execute('''
            CREATE TABLE IF NOT EXISTS events (
                id      INTEGER PRIMARY KEY AUTOINCREMENT,
                time    REAL,
                type    TEXT,
                payload TEXT
            )
        ''')
        await db.execute('''
            CREATE TABLE IF NOT EXISTS checkpoints (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                sim_time   REAL,
                state_blob BLOB,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        await db.commit()
    log.info('database_initialized', path=DB_PATH)
