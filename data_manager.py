"""Local JSON and CSV data persistence, validation, and sample dataset seeding."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import (
    DATA_DIR,
    DEFAULT_SUBJECTS,
    PROFILE_FILE,
    QUIZ_RESULTS_FILE,
    STUDY_PLAN_FILE,
    STUDY_SESSIONS_FILE,
    SUBJECT_TOPICS,
)

QUIZ_COLUMNS = [
    "quiz_id",
    "date",
    "subject",
    "topic",
    "score",
    "max_score",
    "percentage",
    "source",
    "duration_minutes",
]

SESSION_COLUMNS = [
    "session_id",
    "date",
    "subject",
    "topic",
    "duration_minutes",
    "activity_type",
    "completed",
]


def ensure_data_dir() -> None:
    """Create the data storage directory if it does not already exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _default_profile() -> Dict[str, Any]:
    """Return a realistic default student profile for initial demonstration."""
    return {
        "name": "Aarav Sharma",
        "grade_class": "Grade 11 - Science Stream",
        "subjects": list(DEFAULT_SUBJECTS),
        "academic_goals": (
            "Achieve 85%+ overall average in term finals and build strong mastery "
            "in Physics numericals and Organic Chemistry."
        ),
        "daily_goal_hours": 3.5,
        "target_score": 85.0,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def _sample_quiz_records() -> pd.DataFrame:
    """Build realistic multi-week sample quiz records across 5 subjects."""
    today = date.today()
    # (days_ago, subject, topic, score, max_score, source, duration_minutes)
    raw_rows = [
        (27, "Physics", "Laws of Motion", 13, 20, "Manual Entry", 20),
        (25, "Chemistry", "Atomic Structure", 14, 20, "Manual Entry", 18),
        (24, "Mathematics", "Quadratic Equations", 17, 25, "Manual Entry", 25),
        (22, "Biology", "Cell Structure & Function", 17, 20, "Manual Entry", 15),
        (20, "English", "Reading Comprehension", 21, 25, "Manual Entry", 20),
        (18, "Physics", "Electricity & Circuits", 10, 20, "AI Quiz", 15),
        (16, "Chemistry", "Organic Chemistry Basics", 11, 20, "Manual Entry", 20),
        (15, "Mathematics", "Trigonometry", 18, 25, "Manual Entry", 22),
        (13, "Biology", "Human Physiology", 17, 20, "AI Quiz", 14),
        (11, "Physics", "Laws of Motion", 11, 20, "AI Quiz", 16),
        (10, "Chemistry", "Chemical Bonding", 15, 20, "Manual Entry", 18),
        (9, "English", "Grammar & Syntax", 18, 20, "AI Quiz", 12),
        (8, "Mathematics", "Quadratic Equations", 21, 25, "AI Quiz", 20),
        (6, "Chemistry", "Organic Chemistry Basics", 12, 20, "AI Quiz", 15),
        (5, "Biology", "Genetics & Heredity", 16, 20, "Manual Entry", 18),
        (4, "Mathematics", "Trigonometry", 22, 25, "AI Quiz", 20),
        (3, "Physics", "Optics & Light", 13, 20, "Manual Entry", 17),
        (2, "Chemistry", "Acids, Bases & Salts", 16, 20, "AI Quiz", 14),
        (1, "Biology", "Plant Photosynthesis", 18, 20, "AI Quiz", 12),
        (1, "English", "Literary Devices", 17, 20, "AI Quiz", 12),
    ]

    records = []
    for idx, (days_ago, subj, topic, score, max_score, source, dur) in enumerate(raw_rows, start=1):
        rec_date = (today - timedelta(days=days_ago)).isoformat()
        pct = round((score / max_score) * 100.0, 1)
        records.append(
            {
                "quiz_id": f"QZ-{1000 + idx}",
                "date": rec_date,
                "subject": subj,
                "topic": topic,
                "score": float(score),
                "max_score": float(max_score),
                "percentage": pct,
                "source": source,
                "duration_minutes": int(dur),
            }
        )
    return pd.DataFrame(records, columns=QUIZ_COLUMNS)


def _sample_study_sessions() -> pd.DataFrame:
    """Build realistic completed study session logs over the past 14 days."""
    today = date.today()
    raw_sessions = [
        (13, "Physics", "Laws of Motion", 50, "Concept Review"),
        (12, "Mathematics", "Quadratic Equations", 60, "Practice Problems"),
        (11, "Chemistry", "Chemical Bonding", 45, "Concept Review"),
        (10, "Biology", "Human Physiology", 40, "Active Recall"),
        (9, "Physics", "Electricity & Circuits", 45, "Practice Problems"),
        (8, "English", "Grammar & Syntax", 35, "Active Recall"),
        (7, "Mathematics", "Trigonometry", 60, "Practice Problems"),
        (6, "Chemistry", "Organic Chemistry Basics", 50, "Concept Review"),
        (5, "Biology", "Genetics & Heredity", 45, "Concept Review"),
        (4, "Mathematics", "Trigonometry", 55, "Practice Problems"),
        (3, "Physics", "Optics & Light", 45, "Concept Review"),
        (2, "Chemistry", "Acids, Bases & Salts", 40, "Active Recall"),
        (1, "Biology", "Plant Photosynthesis", 45, "Active Recall"),
        (0, "Physics", "Electricity & Circuits", 45, "Practice Problems"),
        (0, "Mathematics", "Probability & Statistics", 40, "Concept Review"),
    ]

    rows = []
    for idx, (days_ago, subj, topic, mins, activity) in enumerate(raw_sessions, start=1):
        rows.append(
            {
                "session_id": f"SS-{2000 + idx}",
                "date": (today - timedelta(days=days_ago)).isoformat(),
                "subject": subj,
                "topic": topic,
                "duration_minutes": int(mins),
                "activity_type": activity,
                "completed": True,
            }
        )
    return pd.DataFrame(rows, columns=SESSION_COLUMNS)


def initialize_data_if_missing() -> None:
    """Seed local JSON and CSV files with sample student data on first run."""
    ensure_data_dir()

    if not PROFILE_FILE.exists():
        save_profile(_default_profile())

    if not QUIZ_RESULTS_FILE.exists():
        _sample_quiz_records().to_csv(QUIZ_RESULTS_FILE, index=False)

    if not STUDY_SESSIONS_FILE.exists():
        _sample_study_sessions().to_csv(STUDY_SESSIONS_FILE, index=False)

    if not STUDY_PLAN_FILE.exists():
        save_study_plan({"daily_hours": 3.5, "generated_at": "", "daily_tasks": [], "weekly_plan": {}})


def reset_to_sample_data() -> None:
    """Restore all stored data files back to the built-in demonstration dataset."""
    ensure_data_dir()
    save_profile(_default_profile())
    _sample_quiz_records().to_csv(QUIZ_RESULTS_FILE, index=False)
    _sample_study_sessions().to_csv(STUDY_SESSIONS_FILE, index=False)
    save_study_plan({"daily_hours": 3.5, "generated_at": "", "daily_tasks": [], "weekly_plan": {}})


def load_profile() -> Dict[str, Any]:
    """Load the student profile from disk."""
    initialize_data_if_missing()
    try:
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Ensure all expected keys exist
        defaults = _default_profile()
        for k, v in defaults.items():
            data.setdefault(k, v)
        return data
    except (json.JSONDecodeError, OSError):
        profile = _default_profile()
        save_profile(profile)
        return profile


def validate_profile(
    name: str,
    grade_class: str,
    subjects: List[str],
    academic_goals: str,
    daily_goal_hours: float,
    target_score: float,
) -> Tuple[bool, str]:
    """Validate student profile inputs before persisting."""
    if not name or not name.strip():
        return False, "Student name cannot be empty."
    if len(name.strip()) < 2:
        return False, "Student name must be at least 2 characters."
    if not grade_class or not grade_class.strip():
        return False, "Class / Grade cannot be empty."
    if not subjects:
        return False, "Please select at least one active subject."
    if not academic_goals or not academic_goals.strip():
        return False, "Please enter a brief academic goal."
    if daily_goal_hours < 0.5 or daily_goal_hours > 14.0:
        return False, "Daily study goal must be between 0.5 and 14.0 hours."
    if target_score < 30.0 or target_score > 100.0:
        return False, "Target score must be between 30% and 100%."
    return True, ""


def save_profile(profile: Dict[str, Any]) -> None:
    """Persist student profile dictionary to JSON."""
    ensure_data_dir()
    profile_copy = dict(profile)
    profile_copy["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(profile_copy, f, indent=2)


def load_quiz_results() -> pd.DataFrame:
    """Load quiz results CSV as a typed DataFrame sorted chronologically."""
    initialize_data_if_missing()
    try:
        df = pd.read_csv(QUIZ_RESULTS_FILE)
        if df.empty:
            return pd.DataFrame(columns=QUIZ_COLUMNS)
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
        df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0)
        df["max_score"] = pd.to_numeric(df["max_score"], errors="coerce").fillna(100.0)
        df["percentage"] = pd.to_numeric(df["percentage"], errors="coerce").fillna(0.0)
        df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce").fillna(15).astype(int)
        df = df.dropna(subset=["date_dt"]).sort_values("date_dt").reset_index(drop=True)
        return df
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame(columns=QUIZ_COLUMNS)


def validate_quiz_entry(
    subject: str,
    topic: str,
    score: float,
    max_score: float,
    quiz_date: date,
    duration_minutes: int,
) -> Tuple[bool, str]:
    """Validate quiz or exam score entry inputs."""
    if not subject or not subject.strip():
        return False, "Please select a valid subject."
    if not topic or not topic.strip():
        return False, "Please select or enter a topic."
    if max_score <= 0:
        return False, "Maximum score must be greater than 0."
    if score < 0 or score > max_score:
        return False, f"Obtained score must be between 0 and {max_score:g}."
    if quiz_date > date.today():
        return False, "Quiz date cannot be in the future."
    if duration_minutes < 1 or duration_minutes > 300:
        return False, "Duration must be between 1 and 300 minutes."
    return True, ""


def add_quiz_result(
    subject: str,
    topic: str,
    score: float,
    max_score: float,
    quiz_date: Optional[date] = None,
    source: str = "Manual Entry",
    duration_minutes: int = 15,
) -> Dict[str, Any]:
    """Append a validated quiz record to the CSV store and return the new row."""
    ensure_data_dir()
    rec_date = quiz_date or date.today()
    percentage = round((float(score) / float(max_score)) * 100.0, 1)
    new_row = {
        "quiz_id": f"QZ-{uuid.uuid4().hex[:6].upper()}",
        "date": rec_date.isoformat(),
        "subject": subject.strip(),
        "topic": topic.strip(),
        "score": round(float(score), 2),
        "max_score": round(float(max_score), 2),
        "percentage": percentage,
        "source": source,
        "duration_minutes": int(duration_minutes),
    }

    df = load_quiz_results()
    clean_df = df[QUIZ_COLUMNS] if not df.empty else pd.DataFrame(columns=QUIZ_COLUMNS)
    updated = pd.concat([clean_df, pd.DataFrame([new_row])], ignore_index=True)
    updated.to_csv(QUIZ_RESULTS_FILE, index=False)
    return new_row


def load_study_sessions() -> pd.DataFrame:
    """Load study sessions CSV as a typed DataFrame."""
    initialize_data_if_missing()
    try:
        df = pd.read_csv(STUDY_SESSIONS_FILE)
        if df.empty:
            return pd.DataFrame(columns=SESSION_COLUMNS)
        df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
        df["duration_minutes"] = pd.to_numeric(df["duration_minutes"], errors="coerce").fillna(30).astype(int)
        df["completed"] = df["completed"].astype(bool)
        df = df.dropna(subset=["date_dt"]).sort_values("date_dt").reset_index(drop=True)
        return df
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame(columns=SESSION_COLUMNS)


def add_study_session(
    subject: str,
    topic: str,
    duration_minutes: int,
    activity_type: str = "Focused Study",
    session_date: Optional[date] = None,
    completed: bool = True,
) -> Dict[str, Any]:
    """Log a completed study session to CSV."""
    ensure_data_dir()
    rec_date = session_date or date.today()
    new_row = {
        "session_id": f"SS-{uuid.uuid4().hex[:6].upper()}",
        "date": rec_date.isoformat(),
        "subject": subject.strip(),
        "topic": topic.strip(),
        "duration_minutes": int(duration_minutes),
        "activity_type": activity_type,
        "completed": bool(completed),
    }
    df = load_study_sessions()
    clean_df = df[SESSION_COLUMNS] if not df.empty else pd.DataFrame(columns=SESSION_COLUMNS)
    updated = pd.concat([clean_df, pd.DataFrame([new_row])], ignore_index=True)
    updated.to_csv(STUDY_SESSIONS_FILE, index=False)
    return new_row


def load_study_plan() -> Dict[str, Any]:
    """Load the saved study plan JSON."""
    initialize_data_if_missing()
    try:
        with open(STUDY_PLAN_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"daily_hours": 3.5, "generated_at": "", "daily_tasks": [], "weekly_plan": {}}


def save_study_plan(plan: Dict[str, Any]) -> None:
    """Persist the study plan JSON."""
    ensure_data_dir()
    with open(STUDY_PLAN_FILE, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)


def get_topics_for_subject(subject: str) -> List[str]:
    """Return known topics for a subject, with a safe fallback for custom subjects."""
    return SUBJECT_TOPICS.get(subject, [f"{subject} Fundamentals", f"{subject} Practice & Revision"])
