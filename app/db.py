import os
import sqlite3
from contextlib import contextmanager

DB = os.getenv("DB_PATH", "data/app.db")


@contextmanager
def connect():
    con = sqlite3.connect(DB, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS predictions(
        id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        features TEXT, predicted REAL, model_version TEXT, real_price REAL)""")
    try:
        with con:
            yield con
    finally:
        con.close()
