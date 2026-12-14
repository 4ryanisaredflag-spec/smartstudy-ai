"""Configuration constants, curriculum taxonomy, and theme palette for SmartStudy AI."""

from pathlib import Path
import os
from dotenv import load_dotenv

# Load environment variables from .env if present
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
PROFILE_FILE = DATA_DIR / "student_profile.json"
QUIZ_RESULTS_FILE = DATA_DIR / "quiz_results.csv"
STUDY_SESSIONS_FILE = DATA_DIR / "study_sessions.csv"
STUDY_PLAN_FILE = DATA_DIR / "study_plan.json"

# Optional external AI API keys (app works fully offline without them)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Core curriculum subjects and school-level topics
SUBJECT_TOPICS = {
    "Physics": [
        "Laws of Motion",
        "Work, Energy & Power",
        "Optics & Light",
        "Electricity & Circuits",
        "Thermodynamics",
    ],
    "Chemistry": [
        "Atomic Structure",
        "Chemical Bonding",
        "Acids, Bases & Salts",
        "Organic Chemistry Basics",
        "Periodic Classification",
    ],
    "Biology": [
        "Cell Structure & Function",
        "Human Physiology",
        "Genetics & Heredity",
        "Plant Photosynthesis",
        "Ecology & Environment",
    ],
    "Mathematics": [
        "Quadratic Equations",
        "Trigonometry",
        "Probability & Statistics",
        "Coordinate Geometry",
        "Differential Calculus",
    ],
    "English": [
        "Reading Comprehension",
        "Grammar & Syntax",
        "Vocabulary & Usage",
        "Essay & Precis Writing",
        "Literary Devices",
    ],
}

DEFAULT_SUBJECTS = list(SUBJECT_TOPICS.keys())

# Performance thresholds
STRONG_THRESHOLD = 80.0
MODERATE_THRESHOLD = 65.0

# Theme palette (Light theme with Blue, Purple & White accents)
COLORS = {
    "primary_blue": "#2563EB",
    "deep_blue": "#1E40AF",
    "soft_blue": "#EFF6FF",
    "accent_purple": "#7C3AED",
    "soft_purple": "#F5F3FF",
    "white": "#FFFFFF",
    "bg_light": "#F8FAFC",
    "border": "#E2E8F0",
    "text_dark": "#0F172A",
    "text_muted": "#475569",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

SUBJECT_COLORS = {
    "Physics": "#2563EB",
    "Chemistry": "#7C3AED",
    "Biology": "#0EA5E9",
    "Mathematics": "#6366F1",
    "English": "#8B5CF6",
}
