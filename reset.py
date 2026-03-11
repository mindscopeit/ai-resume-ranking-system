# reset_db.py

from database import Database
import os
from config import MODEL_PATH

def reset():
    db = Database()
    db.reset_database()
    if os.path.exists(MODEL_PATH):
        os.remove(MODEL_PATH)
    print("Database and model file have been reset.")

if __name__ == "__main__":
    reset()