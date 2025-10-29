import sqlite3
import time

DB_NAME = "sentiment_data.db"

def init_db():
    """Initializes the database and creates the table if it doesn't exist."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS news_analysis (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp INTEGER NOT NULL,
            source TEXT,
            sentiment TEXT NOT NULL,
            sentiment_confidence REAL NOT NULL,
            impact_score REAL NOT NULL,
            summary TEXT
        )
    """)
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

def save_analysis(source: str, sentiment: str, confidence: float, impact_score: float, summary: str):
    """Saves an analysis result to the database."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO news_analysis (timestamp, source, sentiment, sentiment_confidence, impact_score, summary)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (int(time.time()), source, sentiment, confidence, impact_score, summary))
    conn.commit()
    conn.close()

def get_sentiment_trends(limit: int = 10):
    """Retrieves the latest full analysis records for trend and history."""
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row # This allows accessing columns by name
    cursor = conn.cursor()
    cursor.execute("""
        SELECT *
        FROM news_analysis 
        ORDER BY timestamp DESC 
        LIMIT ?
    """, (limit,))
    results = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return results
