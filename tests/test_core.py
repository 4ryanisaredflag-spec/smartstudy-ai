"""Automated test suite covering data persistence, ML analytics, recommendations, planner, quiz engine, and Streamlit UI."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import data_manager
from ml_analyzer import compute_overall_summary, compute_subject_metrics, compute_topic_metrics
from quiz_engine import evaluate_quiz, generate_quiz
from recommender import generate_progress_feedback, generate_recommendations
from study_planner import DAYS_OF_WEEK, generate_study_plan


@pytest.fixture()
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect data_manager file paths to a temporary directory for clean isolated tests."""
    monkeypatch.setattr(data_manager, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_manager, "PROFILE_FILE", tmp_path / "student_profile.json")
    monkeypatch.setattr(data_manager, "QUIZ_RESULTS_FILE", tmp_path / "quiz_results.csv")
    monkeypatch.setattr(data_manager, "STUDY_SESSIONS_FILE", tmp_path / "study_sessions.csv")
    monkeypatch.setattr(data_manager, "STUDY_PLAN_FILE", tmp_path / "study_plan.json")
    data_manager.initialize_data_if_missing()
    return tmp_path


def test_sample_data_seeding_and_persistence(isolated_data_dir: Path) -> None:
    profile = data_manager.load_profile()
    assert profile["name"] == "Aarav Sharma"
    assert len(profile["subjects"]) == 5

    quizzes = data_manager.load_quiz_results()
    sessions = data_manager.load_study_sessions()
    assert len(quizzes) >= 15
    assert quizzes["subject"].nunique() == 5
    assert len(sessions) >= 10

    # Add a new quiz score and verify persistence
    added = data_manager.add_quiz_result("Physics", "Laws of Motion", 18, 20, date.today(), "Manual Entry", 20)
    assert added["percentage"] == 90.0
    updated_quizzes = data_manager.load_quiz_results()
    assert len(updated_quizzes) == len(quizzes) + 1


def test_input_validation_rules() -> None:
    ok, _ = data_manager.validate_quiz_entry("Physics", "Optics & Light", 15, 20, date.today(), 20)
    assert ok

    bad_score, msg = data_manager.validate_quiz_entry("Physics", "Optics & Light", 25, 20, date.today(), 20)
    assert not bad_score
    assert "between 0 and 20" in msg

    bad_profile, p_msg = data_manager.validate_profile("", "Grade 11", ["Physics"], "Improve", 3.0, 85.0)
    assert not bad_profile
    assert "empty" in p_msg.lower()


def test_ml_analyzer_and_recommendations(isolated_data_dir: Path) -> None:
    profile = data_manager.load_profile()
    quizzes = data_manager.load_quiz_results()
    sessions = data_manager.load_study_sessions()

    subj_df = compute_subject_metrics(quizzes, profile["subjects"], sessions)
    topic_df = compute_topic_metrics(quizzes, profile["subjects"])
    summary = compute_overall_summary(quizzes, sessions, profile)

    assert set(subj_df["subject"]) == set(profile["subjects"])
    assert "ml_cluster" in subj_df.columns
    assert subj_df["ml_cluster"].isin(["High Mastery", "Developing", "Priority Focus"]).any()
    assert summary["total_quizzes"] == len(quizzes)
    assert summary["total_study_hours"] > 0

    recs = generate_recommendations(subj_df, topic_df, profile, use_external_llm=False)
    assert recs["next_subject"] is not None
    # Weakest subject (Physics in sample data) should rank first
    assert recs["next_subject"]["subject"] == "Physics"
    assert "Priority" in recs["next_subject"]["why_recommended"]

    fb = generate_progress_feedback(summary, subj_df)
    assert fb["headline"]
    assert fb["message"]


def test_study_planner_weights_weak_subjects_and_adds_breaks(isolated_data_dir: Path) -> None:
    profile = data_manager.load_profile()
    quizzes = data_manager.load_quiz_results()
    sessions = data_manager.load_study_sessions()
    subj_df = compute_subject_metrics(quizzes, profile["subjects"], sessions)
    topic_df = compute_topic_metrics(quizzes, profile["subjects"])

    plan = generate_study_plan(daily_hours=4.0, subject_df=subj_df, topic_df=topic_df, start_hour=16, session_minutes=45, break_minutes=10)
    study_tasks = [t for t in plan["daily_tasks"] if not t["is_break"]]
    break_tasks = [t for t in plan["daily_tasks"] if t["is_break"]]

    assert len(study_tasks) >= 4
    assert len(break_tasks) == len(study_tasks) - 1
    assert set(plan["weekly_plan"].keys()) == set(DAYS_OF_WEEK)

    # First block should prioritize the highest-priority weak subject (Physics)
    assert study_tasks[0]["subject"] == "Physics"


def test_quiz_generator_all_curriculum_topics_and_grading() -> None:
    for subject, topics in config.SUBJECT_TOPICS.items():
        for topic in topics:
            q_pack = generate_quiz(subject, topic, num_questions=3, use_external_llm=False)
            assert len(q_pack["questions"]) == 3
            for q in q_pack["questions"]:
                assert len(q["options"]) == 4
                assert q["answer"] in q["options"]

    # Test evaluation logic
    sample_q = generate_quiz("Mathematics", "Quadratic Equations", num_questions=4, use_external_llm=False)
    answers = {i: q["answer"] for i, q in enumerate(sample_q["questions"])}
    answers[0] = "__WRONG__"
    res = evaluate_quiz(sample_q["questions"], answers)
    assert res["score"] == 3
    assert res["max_score"] == 4
    assert res["percentage"] == 75.0


def test_streamlit_app_smoke_all_pages(isolated_data_dir: Path) -> None:
    """Smoke-test rendering app.py via Streamlit AppTest across navigation pages."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()
    assert not at.exception

    # Navigate through every sidebar radio page and verify zero runtime exceptions
    for page_label in [
        "📊 Performance Analysis",
        "🤖 AI Study Recommendations",
        "🗓️ Smart Study Planner",
        "📝 AI Quiz Generator",
        "📈 Progress Tracking",
        "👤 Student Profile",
    ]:
        at.sidebar.radio[0].set_value(page_label).run()
        assert not at.exception, f"Exception on page {page_label}: {at.exception}"


def test_streamlit_interactive_quiz_planner_and_profile_flows(isolated_data_dir: Path) -> None:
    """Verify end-to-end interactive forms in Quiz Generator, Study Planner, and Profile."""
    from streamlit.testing.v1 import AppTest

    initial_quizzes = len(data_manager.load_quiz_results())
    initial_sessions = len(data_manager.load_study_sessions())

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    at.run()

    # 1. Generate and submit an AI Quiz
    at.sidebar.radio[0].set_value("📝 AI Quiz Generator").run()
    gen_btn = [b for b in at.button if "Generate Quiz" in b.label][0]
    gen_btn.click().run()
    assert not at.exception
    assert len(at.main.radio) == 4

    # Select option 0 for each question radio in main area
    for r in at.main.radio:
        r.set_value(r.options[0])
    submit_quiz_btn = [b for b in at.button if "Submit Quiz" in b.label][0]
    submit_quiz_btn.click().run()
    assert not at.exception
    assert len(data_manager.load_quiz_results()) == initial_quizzes + 1

    # 2. Generate Study Plan and complete first study task
    at.sidebar.radio[0].set_value("🗓️ Smart Study Planner").run()
    plan_btn = [b for b in at.button if "Generate Personalized" in b.label][0]
    plan_btn.click().run()
    assert not at.exception
    assert len(at.checkbox) >= 1
    at.checkbox[0].check().run()
    assert not at.exception
    assert len(data_manager.load_study_sessions()) == initial_sessions + 1

    # 3. Update Student Profile and verify persistence
    at.sidebar.radio[0].set_value("👤 Student Profile").run()
    at.text_input[0].set_value("Riya Verma")
    save_btn = [b for b in at.button if "Save Profile" in b.label][0]
    save_btn.click().run()
    assert not at.exception
    assert data_manager.load_profile()["name"] == "Riya Verma"

