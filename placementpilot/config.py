"""Project-wide settings and job board identifiers."""
import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "placementpilot.db"
REQUEST_TIMEOUT = 20

GREENHOUSE_BOARDS = {
    "Lynx Analytics": "lynxanalytics",
    "Razorpay": "razorpaysoftwareprivatelimited",
    "Sigmoid": "sigmoid",
}
LEVER_BOARDS = {"Appen": "appen-2"}
