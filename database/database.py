
import sqlite3
import os
from datetime import datetime

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DB_PATH = os.path.join(
    BASE_DIR,
    "database",
    "cardioai.db"
)


def connect_db():

    return sqlite3.connect(DB_PATH)


def create_tables():

    connection = connect_db()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction TEXT NOT NULL,
            confidence REAL,
            created_at TEXT
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(prediction, confidence):

    connection = connect_db()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO predictions
        (prediction, confidence, created_at)
        VALUES (?, ?, ?)
    """, (
        prediction,
        float(confidence),
        datetime.now().isoformat()
    ))

    connection.commit()
    connection.close()


def get_predictions():

    connection = connect_db()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    results = cursor.fetchall()

    connection.close()

    return results


if __name__ == "__main__":

    create_tables()

    print("Database created successfully!")
# database.py
