# database.py

import sqlite3
import hashlib
from datetime import datetime
from config import DATABASE_PATH

class Database:
    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            # Create resumes table with all columns
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS resumes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    text TEXT,
                    jd_text TEXT,
                    upload_time TIMESTAMP,
                    processed BOOLEAN DEFAULT 0,
                    text_hash TEXT,
                    session_id TEXT
                )
            """)
            # Check for missing columns and add them if needed
            cursor.execute("PRAGMA table_info(resumes)")
            columns = [col[1] for col in cursor.fetchall()]
            if 'text_hash' not in columns:
                cursor.execute("ALTER TABLE resumes ADD COLUMN text_hash TEXT")
            if 'session_id' not in columns:
                cursor.execute("ALTER TABLE resumes ADD COLUMN session_id TEXT")
            # Note: jd_text is already in the CREATE, but if old table exists without it, add it
            if 'jd_text' not in columns:
                cursor.execute("ALTER TABLE resumes ADD COLUMN jd_text TEXT")

            # Create other tables
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    resume_id INTEGER,
                    label INTEGER,
                    feedback_time TIMESTAMP,
                    FOREIGN KEY(resume_id) REFERENCES resumes(id)
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS interviews (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    resume_id INTEGER,
                    offered_time TIMESTAMP,
                    status TEXT DEFAULT 'offered',
                    FOREIGN KEY(resume_id) REFERENCES resumes(id)
                )
            """)
            conn.commit()

    def _compute_hash(self, text):
        return hashlib.sha256(text.encode('utf-8')).hexdigest()

    def add_resume(self, filename, text, jd_text, session_id):
        text_hash = self._compute_hash(text)
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO resumes (filename, text, jd_text, upload_time, text_hash, session_id)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (filename, text, jd_text, datetime.now(), text_hash, session_id))
            conn.commit()
            return cursor.lastrowid

    def add_feedback(self, resume_id, label):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT text_hash, jd_text FROM resumes WHERE id = ?", (resume_id,))
            row = cursor.fetchone()
            if row:
                text_hash, jd_text = row
                cursor.execute("""
                    INSERT INTO feedback (resume_id, label, feedback_time)
                    VALUES (?, ?, ?)
                """, (resume_id, label, datetime.now()))
                cursor.execute("""
                    UPDATE resumes SET processed = 1
                    WHERE text_hash = ? AND jd_text = ?
                """, (text_hash, jd_text))
            conn.commit()

    def skip_resume(self, resume_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT text_hash, jd_text FROM resumes WHERE id = ?", (resume_id,))
            row = cursor.fetchone()
            if row:
                text_hash, jd_text = row
                cursor.execute("""
                    UPDATE resumes SET processed = 1
                    WHERE text_hash = ? AND jd_text = ?
                """, (text_hash, jd_text))
            conn.commit()

    def get_unprocessed_resumes_unique(self, jd_text, session_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT MIN(id) as id, filename, text FROM resumes
                WHERE processed = 0 AND jd_text = ? AND session_id = ?
                GROUP BY text_hash
            """, (jd_text, session_id))
            return cursor.fetchall()

    def get_unlabeled_resumes_for_jd(self, jd_text, session_id):
        return self.get_unprocessed_resumes_unique(jd_text, session_id)

    def get_accepted_resumes_for_jd(self, jd_text):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT MIN(r.id) as id, r.filename, r.text
                FROM resumes r
                JOIN feedback f ON r.id = f.resume_id
                WHERE r.jd_text = ? AND f.label = 1
                GROUP BY r.text_hash
            """, (jd_text,))
            return cursor.fetchall()

    def get_labeled_count(self, jd_text=None):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            if jd_text:
                cursor.execute("""
                    SELECT COUNT(*) FROM feedback f
                    JOIN resumes r ON f.resume_id = r.id
                    WHERE r.jd_text = ?
                """, (jd_text,))
            else:
                cursor.execute("SELECT COUNT(*) FROM feedback")
            return cursor.fetchone()[0]

    def get_labeled_data(self, jd_text):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT r.text, f.label FROM feedback f
                JOIN resumes r ON f.resume_id = r.id
                WHERE r.jd_text = ?
            """, (jd_text,))
            return cursor.fetchall()

    def get_all_resumes_for_jd(self, jd_text):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT r.id, r.filename, r.text, f.label
                FROM resumes r
                LEFT JOIN feedback f ON r.id = f.resume_id
                WHERE r.jd_text = ?
            """, (jd_text,))
            return cursor.fetchall()

    def reset_database(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DROP TABLE IF EXISTS feedback")
            cursor.execute("DROP TABLE IF EXISTS resumes")
            cursor.execute("DROP TABLE IF EXISTS model_meta")
            cursor.execute("DROP TABLE IF EXISTS interviews")
            conn.commit()
        self.init_db()

    def save_model_meta(self, key, value):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("INSERT OR REPLACE INTO model_meta (key, value) VALUES (?, ?)", (key, value))
            conn.commit()

    def get_model_meta(self, key):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT value FROM model_meta WHERE key = ?", (key,))
            row = cursor.fetchone()
            return row[0] if row else None

    def add_interview_offer(self, resume_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO interviews (resume_id, offered_time, status)
                VALUES (?, ?, ?)
            """, (resume_id, datetime.now(), 'offered'))
            conn.commit()

    def get_interview_status(self, resume_id):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT status FROM interviews
                WHERE resume_id = ?
                ORDER BY offered_time DESC LIMIT 1
            """, (resume_id,))
            row = cursor.fetchone()
            return row[0] if row else None