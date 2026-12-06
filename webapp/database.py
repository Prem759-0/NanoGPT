import os
import sqlite3
import json
import uuid
import logging
from datetime import datetime
from contextlib import contextmanager
from typing import List, Dict, Any, Optional

from core.security.secret_hygiene import load_dotenv_defaults, redact_database_url

logger = logging.getLogger("nanogpt-lab")

# Auto-load .env from root if present
_env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".env"))
try:
    load_dotenv_defaults(_env_path)
except Exception as _e:
    logger.warning(f"Failed to parse .env file: {_e}")

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "chats.db"))
DATABASE_URL = os.environ.get("DATABASE_URL")

_DEFAULT_DB_URL = object()

class Database:
    """
    Sovereign Dual Database Engine for Grok / NanoGPT Lab.
    Supports:
    1. Neon PostgreSQL / Supabase (Serverless Cloud Postgres) when DATABASE_URL is configured.
    2. Local SQLite with WAL mode and zero external dependencies when offline or in tests.
    """

    def __init__(
        self,
        db_path: str = DB_PATH,
        db_url: Any = _DEFAULT_DB_URL,
        allow_sqlite_fallback: bool = False
    ):
        """
        Initializes the dual-database engine with strict environment isolation.

        Resolution Strategy:
        1. Default behavior (db_url omitted / _DEFAULT_DB_URL): Uses os.environ.get("DATABASE_URL") if present.
        2. Explicit SQLite selection (db_url is None or db_url == ""): Forces local SQLite; never reads environment.
        3. Explicit PostgreSQL selection (db_url is a non-empty string starting with postgresql:// or postgres://): Uses that exact URL.
        4. Silent fallback policy: If PostgreSQL is requested and connection or schema fails,
           it will only fall back to SQLite if allow_sqlite_fallback=True is explicitly enabled. Otherwise, it fails closed with RuntimeError.
        """
        self.db_path = db_path
        self.allow_sqlite_fallback = allow_sqlite_fallback

        if db_url is _DEFAULT_DB_URL:
            resolved_url = os.environ.get("DATABASE_URL")
        elif db_url is None or db_url == "":
            resolved_url = None
        else:
            resolved_url = str(db_url).strip()

        if resolved_url is None or resolved_url == "":
            self.db_url = None
            self.is_postgres = False
        elif resolved_url.startswith("postgresql://") or resolved_url.startswith("postgres://"):
            self.db_url = resolved_url
            self.is_postgres = True
        elif resolved_url.startswith("sqlite://"):
            self.db_url = resolved_url
            self.is_postgres = False
            raw_path = resolved_url[len("sqlite://"):]
            raw_clean = raw_path.lstrip("/")
            if raw_clean == ":memory:":
                self.db_path = ":memory:"
            elif raw_path.startswith("//"):
                self.db_path = os.path.abspath("/" + raw_path.lstrip("/"))
            elif raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
                self.db_path = os.path.abspath(raw_path.lstrip("/"))
            elif os.name != "nt" and raw_path.startswith("/"):
                self.db_path = os.path.abspath("/" + raw_path.lstrip("/"))
            else:
                if raw_clean:
                    self.db_path = os.path.abspath(raw_clean)
        else:
            raise ValueError(
                f"Unsupported database URL scheme in '{resolved_url}'. "
                "Supported schemes are 'postgresql://', 'postgres://', or 'sqlite://'."
            )
        self._pg_conn = None
        self._mem_conn = None
        import threading
        self._lock = threading.Lock()
        
        if not self.is_postgres and self.db_path != ":memory:":
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            
        self._init_db()

    @contextmanager
    def _get_connection(self):
        if self.is_postgres:
            with self._lock:
                try:
                    import psycopg
                    from psycopg.rows import dict_row
                except ImportError:
                    if self.allow_sqlite_fallback:
                        logger.warning("psycopg library is not installed. Falling back to SQLite per allow_sqlite_fallback=True policy.")
                        self.is_postgres = False
                        psycopg = None
                    else:
                        raise RuntimeError("psycopg library is not installed for requested PostgreSQL database. Silent SQLite fallback is disabled.")

                if self.is_postgres and (self._pg_conn is not None and not getattr(self._pg_conn, "closed", True)):
                    try:
                        self._pg_conn.execute("SELECT 1")
                    except Exception:
                        try:
                            self._pg_conn.close()
                        except Exception:
                            pass
                        self._pg_conn = None

                if self.is_postgres and (self._pg_conn is None or getattr(self._pg_conn, "closed", True)):
                    try:
                        conn_str = self.db_url
                        if conn_str.startswith("postgres://"):
                            conn_str = "postgresql://" + conn_str[len("postgres://"):]
                        self._pg_conn = psycopg.connect(conn_str, row_factory=dict_row, autocommit=True)
                    except Exception as e:
                        if self.allow_sqlite_fallback:
                            logger.warning(f"Failed to connect to Neon ({e}). Falling back to SQLite per allow_sqlite_fallback=True policy.")
                            self.is_postgres = False
                        else:
                            safe_url = redact_database_url(self.db_url)
                            raise RuntimeError(f"Failed to connect to PostgreSQL ({safe_url}): {e}. Silent SQLite fallback is disabled.")

            if self.is_postgres and self._pg_conn is not None:
                yield self._pg_conn
            else:
                conn = self._get_sqlite_connection()
                try:
                    yield conn
                    conn.commit()
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    raise
                finally:
                    if self.db_path != ":memory:":
                        try:
                            conn.close()
                        except Exception:
                            pass
        else:
            conn = self._get_sqlite_connection()
            try:
                yield conn
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise
            finally:
                if self.db_path != ":memory:":
                    try:
                        conn.close()
                    except Exception:
                        pass

    def _get_sqlite_connection(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            with self._lock:
                if self._mem_conn is not None:
                    try:
                        self._mem_conn.execute("SELECT 1;")
                    except Exception:
                        self._mem_conn = None
                if self._mem_conn is None:
                    self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
                    self._mem_conn.row_factory = sqlite3.Row
                    self._mem_conn.execute("PRAGMA foreign_keys = ON;")
                return self._mem_conn

        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)

        if not os.path.exists(self.db_path):
            for suffix in ["-wal", "-shm"]:
                dangling = self.db_path + suffix
                if os.path.exists(dangling):
                    try:
                        os.remove(dangling)
                    except OSError:
                        pass

        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self):
        if self.is_postgres:
            try:
                with self._get_connection() as conn:
                    if not self.is_postgres:
                        raise RuntimeError("Database connection fell back to SQLite")
                    with conn.cursor() as cur:
                        cur.execute("""
                            CREATE TABLE IF NOT EXISTS sessions (
                                id VARCHAR(64) PRIMARY KEY,
                                user_id VARCHAR(128) DEFAULT 'guest',
                                title TEXT NOT NULL,
                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );

                            CREATE TABLE IF NOT EXISTS messages (
                                id SERIAL PRIMARY KEY,
                                session_id VARCHAR(64) NOT NULL REFERENCES sessions (id) ON DELETE CASCADE,
                                role VARCHAR(32) NOT NULL,
                                content TEXT NOT NULL,
                                meta_json TEXT DEFAULT '{}',
                                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );

                            CREATE TABLE IF NOT EXISTS memories (
                                id SERIAL PRIMARY KEY,
                                user_id VARCHAR(128) DEFAULT 'guest',
                                fact TEXT NOT NULL UNIQUE,
                                category VARCHAR(64) DEFAULT 'general',
                                source_session_id VARCHAR(64),
                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );

                            CREATE TABLE IF NOT EXISTS training_pairs (
                                id SERIAL PRIMARY KEY,
                                instruction TEXT NOT NULL,
                                response TEXT NOT NULL,
                                source VARCHAR(64) DEFAULT 'chat',
                                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                            );
                        """)
                    conn.commit()
                return
            except Exception as e:
                if self.allow_sqlite_fallback:
                    logger.error(f"Failed to initialize PostgreSQL schema: {e}. Falling back to SQLite per allow_sqlite_fallback=True policy.")
                    self.is_postgres = False
                else:
                    safe_url = redact_database_url(self.db_url)
                    raise RuntimeError(f"Failed to initialize PostgreSQL schema ({safe_url}): {e}. Silent SQLite fallback is disabled.")

        # SQLite Schema
        conn = self._get_sqlite_connection()
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT DEFAULT 'guest',
                    title TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT DEFAULT '{}',
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT DEFAULT 'guest',
                    fact TEXT NOT NULL UNIQUE,
                    category TEXT DEFAULT 'general',
                    source_session_id TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS training_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    instruction TEXT NOT NULL,
                    response TEXT NOT NULL,
                    source TEXT DEFAULT 'chat',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            try:
                conn.execute("ALTER TABLE sessions ADD COLUMN user_id TEXT DEFAULT 'guest';")
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE memories ADD COLUMN user_id TEXT DEFAULT 'guest';")
            except Exception:
                pass

            conn.executescript("""
                CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions (user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, timestamp);
                CREATE INDEX IF NOT EXISTS idx_memories_created ON memories (created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_training_created ON training_pairs (created_at DESC);
            """)
            conn.commit()
        finally:
            conn.close()

    def _execute(self, query: str, params: tuple = ()):
        """Normalizes and executes a query across PostgreSQL and SQLite."""
        if self.is_postgres:
            pg_query = query.replace("?", "%s")
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(pg_query, params)
                    conn.commit()
                    return cur
        else:
            with self._get_connection() as conn:
                return conn.execute(query, params)

    def create_session(self, title: str = "New Chat", session_id: Optional[str] = None, user_id: str = "guest") -> str:
        s_id = session_id or str(uuid.uuid4())[:8]
        now = datetime.utcnow().isoformat()
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO sessions (id, user_id, title, created_at, updated_at) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
                        (s_id, user_id or "guest", title, now, now)
                    )
                conn.commit()
        else:
            with self._get_connection() as conn:
                conn.execute(
                    "INSERT INTO sessions (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                    (s_id, user_id or "guest", title, now, now)
                )
        return s_id

    def list_sessions(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    if user_id:
                        if user_id in ["guest", "guest_user"]:
                            cur.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE user_id IN ('guest', 'guest_user') ORDER BY updated_at DESC")
                        else:
                            cur.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE user_id = %s ORDER BY updated_at DESC", (user_id,))
                    else:
                        cur.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC")
                    rows = cur.fetchall()
                    return [dict(r) for r in rows]
        else:
            with self._get_connection() as conn:
                if user_id:
                    if user_id in ["guest", "guest_user"]:
                        cursor = conn.execute(
                            "SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE user_id IN ('guest', 'guest_user') ORDER BY updated_at DESC"
                        )
                    else:
                        cursor = conn.execute(
                            "SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE user_id = ? ORDER BY updated_at DESC",
                            (user_id,)
                        )
                else:
                    cursor = conn.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC")
                return [dict(row) for row in cursor.fetchall()]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE id = %s", (session_id,))
                    row = cur.fetchone()
                    return dict(row) if row else None
        else:
            with self._get_connection() as conn:
                cursor = conn.execute("SELECT id, user_id, title, created_at, updated_at FROM sessions WHERE id = ?", (session_id,))
                row = cursor.fetchone()
                return dict(row) if row else None

    def update_session_title(self, session_id: str, title: str):
        """Updates a session title dynamically based on conversation content."""
        now = datetime.utcnow().isoformat()
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("UPDATE sessions SET title = %s, updated_at = %s WHERE id = %s", (title, now, session_id))
                conn.commit()
        else:
            with self._get_connection() as conn:
                conn.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (title, now, session_id))

    def get_session_messages(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, session_id, role, content, meta_json, timestamp 
                        FROM (
                            SELECT id, session_id, role, content, meta_json, timestamp 
                            FROM messages 
                            WHERE session_id = %s 
                            ORDER BY id DESC 
                            LIMIT %s
                        ) sub 
                        ORDER BY id ASC
                        """,
                        (session_id, limit)
                    )
                    rows = cur.fetchall()
        else:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    """
                    SELECT id, session_id, role, content, meta_json, timestamp 
                    FROM (
                        SELECT id, session_id, role, content, meta_json, timestamp 
                        FROM messages 
                        WHERE session_id = ? 
                        ORDER BY id DESC 
                        LIMIT ?
                    ) 
                    ORDER BY id ASC
                    """,
                    (session_id, limit)
                )
                rows = cursor.fetchall()

        results = []
        for r in rows:
            item = dict(r)
            try:
                item["meta"] = json.loads(item.get("meta_json", "{}"))
            except Exception:
                item["meta"] = {}
            results.append(item)
        return results

    def add_message(self, session_id: str, role: str, content: str, meta: Optional[Dict[str, Any]] = None, user_id: str = "guest") -> int:
        now = datetime.utcnow().isoformat()
        meta_str = json.dumps(meta or {})
        
        # Ensure session exists
        if not self.get_session(session_id):
            title = content[:30] + "..." if len(content) > 30 else content
            self.create_session(title=title, session_id=session_id, user_id=user_id)

        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO messages (session_id, role, content, meta_json, timestamp) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                        (session_id, role, content, meta_str, now)
                    )
                    msg_id = cur.fetchone()["id"]
                    cur.execute("UPDATE sessions SET updated_at = %s WHERE id = %s", (now, session_id))
                conn.commit()
                return msg_id
        else:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "INSERT INTO messages (session_id, role, content, meta_json, timestamp) VALUES (?, ?, ?, ?, ?)",
                    (session_id, role, content, meta_str, now)
                )
                msg_id = cursor.lastrowid
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
                return msg_id

    def delete_session(self, session_id: str):
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM sessions WHERE id = %s", (session_id,))
                conn.commit()
        else:
            with self._get_connection() as conn:
                conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def rename_session(self, session_id: str, new_title: str):
        now = datetime.utcnow().isoformat()
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("UPDATE sessions SET title = %s, updated_at = %s WHERE id = %s", (new_title, now, session_id))
                conn.commit()
        else:
            with self._get_connection() as conn:
                conn.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?", (new_title, now, session_id))

    def add_memory(self, fact: str, category: str = "general", session_id: Optional[str] = None, user_id: str = "guest") -> Optional[int]:
        fact_clean = fact.strip()
        if not fact_clean:
            return None
        now = datetime.utcnow().isoformat()
        if self.is_postgres:
            try:
                with self._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO memories (user_id, fact, category, source_session_id, created_at) VALUES (%s, %s, %s, %s, %s) ON CONFLICT (fact) DO NOTHING RETURNING id",
                            (user_id or "guest", fact_clean, category, session_id, now)
                        )
                        res = cur.fetchone()
                        conn.commit()
                        return res["id"] if res else None
            except Exception:
                return None
        else:
            with self._get_connection() as conn:
                try:
                    cursor = conn.execute(
                        "INSERT INTO memories (user_id, fact, category, source_session_id, created_at) VALUES (?, ?, ?, ?, ?)",
                        (user_id or "guest", fact_clean, category, session_id, now)
                    )
                    return cursor.lastrowid
                except sqlite3.IntegrityError:
                    return None

    def list_memories(self, limit: int = 100, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    if user_id:
                        cur.execute("SELECT id, user_id, fact, category, source_session_id, created_at FROM memories WHERE user_id = %s ORDER BY id DESC LIMIT %s", (user_id, limit))
                    else:
                        cur.execute("SELECT id, user_id, fact, category, source_session_id, created_at FROM memories ORDER BY id DESC LIMIT %s", (limit,))
                    return [dict(r) for r in cur.fetchall()]
        else:
            with self._get_connection() as conn:
                if user_id:
                    cursor = conn.execute(
                        "SELECT id, user_id, fact, category, source_session_id, created_at FROM memories WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                        (user_id, limit)
                    )
                else:
                    cursor = conn.execute(
                        "SELECT id, user_id, fact, category, source_session_id, created_at FROM memories ORDER BY id DESC LIMIT ?",
                        (limit,)
                    )
                return [dict(row) for row in cursor.fetchall()]

    def get_memory(self, memory_id: int) -> Optional[Dict[str, Any]]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, user_id, fact, category, source_session_id, created_at FROM memories WHERE id = %s",
                        (memory_id,),
                    )
                    row = cur.fetchone()
                    return dict(row) if row else None
        else:
            with self._get_connection() as conn:
                cursor = conn.execute(
                    "SELECT id, user_id, fact, category, source_session_id, created_at FROM memories WHERE id = ?",
                    (memory_id,),
                )
                row = cursor.fetchone()
                return dict(row) if row else None

    def delete_memory(self, memory_id: int) -> bool:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM memories WHERE id = %s", (memory_id,))
                    rc = cur.rowcount
                conn.commit()
                return rc > 0
        else:
            with self._get_connection() as conn:
                cursor = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                return cursor.rowcount > 0

    def get_user_chat_stats(self, user_id: str) -> Dict[str, Any]:
        if self.is_postgres:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) as total_sessions FROM sessions WHERE user_id = %s", (user_id,))
                    s_count = cur.fetchone()["total_sessions"]
                    cur.execute("""
                        SELECT COUNT(m.id) as total_messages 
                        FROM messages m 
                        JOIN sessions s ON m.session_id = s.id 
                        WHERE s.user_id = %s
                    """, (user_id,))
                    m_count = cur.fetchone()["total_messages"]
                    cur.execute("SELECT COUNT(*) as total_memories FROM memories WHERE user_id = %s", (user_id,))
                    mem_count = cur.fetchone()["total_memories"]
                    return {
                        "user_id": user_id,
                        "engine": "Neon PostgreSQL",
                        "total_sessions": s_count,
                        "total_messages": m_count,
                        "total_memories": mem_count
                    }
        else:
            with self._get_connection() as conn:
                s_count = conn.execute("SELECT COUNT(*) FROM sessions WHERE user_id = ?", (user_id,)).fetchone()[0]
                m_count = conn.execute("""
                    SELECT COUNT(m.id) 
                    FROM messages m 
                    JOIN sessions s ON m.session_id = s.id 
                    WHERE s.user_id = ?
                """, (user_id,)).fetchone()[0]
                mem_count = conn.execute("SELECT COUNT(*) FROM memories WHERE user_id = ?", (user_id,)).fetchone()[0]
                return {
                    "user_id": user_id,
                    "engine": "SQLite WAL",
                    "total_sessions": s_count,
                    "total_messages": m_count,
                    "total_memories": mem_count
                }

    def log_training_pair(self, instruction: str, response: str, source: str = "chat") -> Optional[int]:
        now = datetime.utcnow().isoformat()
        if self.is_postgres:
            try:
                with self._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO training_pairs (instruction, response, source, created_at) VALUES (%s, %s, %s, %s) RETURNING id",
                            (instruction, response, source, now)
                        )
                        res = cur.fetchone()
                        return res["id"] if res else None
            except Exception as e:
                logger.warning(f"Error logging training pair to Neon: {e}")
                return None
        else:
            with self._get_connection() as conn:
                cur = conn.execute(
                    "INSERT INTO training_pairs (instruction, response, source, created_at) VALUES (?, ?, ?, ?)",
                    (instruction, response, source, now)
                )
                return cur.lastrowid

    def count_training_pairs(self) -> int:
        if self.is_postgres:
            try:
                with self._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute("SELECT COUNT(*) as cnt FROM training_pairs")
                        row = cur.fetchone()
                        return row["cnt"] if row else 0
            except Exception:
                return 0
        else:
            with self._get_connection() as conn:
                return conn.execute("SELECT COUNT(*) FROM training_pairs").fetchone()[0]

    def list_training_pairs(self, limit: int = 200) -> List[Dict[str, Any]]:
        if self.is_postgres:
            try:
                with self._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute("SELECT id, instruction, response, source, created_at FROM training_pairs ORDER BY id DESC LIMIT %s", (limit,))
                        return [dict(r) for r in cur.fetchall()]
            except Exception:
                return []
        else:
            with self._get_connection() as conn:
                cur = conn.execute("SELECT id, instruction, response, source, created_at FROM training_pairs ORDER BY id DESC LIMIT ?", (limit,))
                return [dict(r) for r in cur.fetchall()]

# Global singleton database instance
db = Database()
