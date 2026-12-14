"""Personalized study recommendation engine combining Scikit-learn analytics, rule-based pedagogy, and optional LLM coaching."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import GEMINI_API_KEY, OPENAI_API_KEY
from ml_analyzer import get_ml_backend_name


def get_ai_mode_info() -> Dict[str, str]:
    """Report the active recommendation mode transparently without fake AI claims."""
    ml_backend = get_ml_backend_name()
    if OPENAI_API_KEY:
        return {
            "mode": "Hybrid ML + OpenAI API",
            "detail": f"{ml_backend} priority scoring + OpenAI study tips (with local fallback).",
            "is_external": "true",
        }
    if GEMINI_API_KEY:
        return {
            "mode": "Hybrid ML + Gemini API",
            "detail": f"{ml_backend} priority scoring + Gemini study tips (with local fallback).",
            "is_external": "true",
        }
    return {
        "mode": "Offline ML + Rule-Based Engine",
        "detail": (
            f"100% local execution using {ml_backend} for priority scoring/clustering "
            "and deterministic pedagogical rules for study strategies."
        ),
        "is_external": "false",
    }


def _fetch_optional_llm_tip(prompt: str) -> Optional[str]:
    """Optionally enrich a recommendation via OpenAI or Gemini if API key is configured.

    Falls back to None on any network/auth failure so the app always works offline.
    """
    if OPENAI_API_KEY:
        try:
            payload = json.dumps(
                {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "You are an encouraging school tutor. Give a concise 2-sentence study tip."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 120,
                    "temperature": 0.5,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
            return None

    if GEMINI_API_KEY:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
            )
            payload = json.dumps(
                {
                    "contents": [
                        {
                            "parts": [
                                {
                                    "text": (
                                        "You are a concise school study coach. Give a practical 2-sentence study tip:\n"
                                        + prompt
                                    )
                                }
                            ]
                        }
                    ]
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, json.JSONDecodeError):
            return None

    return None


def _rule_based_strategy(
    subject: str,
    avg_score: Optional[float],
    trend_slope: float,
    weak_topics: List[str],
    days_since_last: int,
) -> Dict[str, str]:
    """Generate transparent, rule-based pedagogical guidance tailored to metrics."""
    topic_str = ", ".join(weak_topics[:2]) if weak_topics else f"{subject} core concepts"

    if avg_score is None or np.isnan(avg_score):
        return {
            "action_title": f"Take a baseline diagnostic quiz in {subject}",
            "study_strategy": (
                f"Start with a 25-minute concept overview of {topic_str}, then complete a 5-question "
                "AI Quiz to establish your baseline score for ML tracking."
            ),
        }

    if avg_score < 65.0:
        if trend_slope < 0:
            strategy = (
                f"Your {subject} scores are declining ({trend_slope:+.1f} pts/quiz). Pause timed drills briefly, "
                f"re-read foundational notes on {topic_str}, solve 5 worked examples step-by-step, and re-test."
            )
            title = f"Rebuild core foundations in {topic_str}"
        else:
            strategy = (
                f"Focus 60% of your next {subject} block on active problem-solving in {topic_str}. "
                "Write down mistake patterns in an error log before taking a follow-up quiz."
            )
            title = f"Intensive targeted practice on {topic_str}"
    elif avg_score < 80.0:
        if days_since_last >= 5:
            strategy = (
                f"It has been {days_since_last} days since your last {subject} assessment. Use spaced repetition "
                f"flashcards on {topic_str} for 20 minutes, followed by a timed 10-question check."
            )
            title = f"Spaced-repetition refresh on {topic_str}"
        else:
            strategy = (
                f"You are in the developing range ({avg_score:.1f}%). Drill medium-to-hard questions in {topic_str} "
                "to push your average past the 80% mastery mark."
            )
            title = f"Push {subject} from Moderate to Strong (80%+)"
    else:
        strategy = (
            f"Strong mastery ({avg_score:.1f}%)! Maintain retention with a quick 20-minute weekly mixed review "
            f"covering {topic_str} and focus extra study hours on weaker subjects."
        )
        title = f"Maintain mastery in {subject} via light recall"

    return {"action_title": title, "study_strategy": strategy}


def _build_explanation(row: pd.Series, weak_topics: List[str], target_score: float) -> str:
    """Create a transparent data-backed explanation of why the recommendation was generated."""
    subj = row["subject"]
    avg = row["avg_score"]
    slope = row["trend_slope"]
    days = int(row["days_since_last"])
    cluster = row["ml_cluster"]
    priority = row["priority_score"]

    if pd.isna(avg):
        return (
            f"No quiz scores recorded for {subj} yet. Priority score ({priority:.0f}/100) is elevated "
            "to establish a performance baseline."
        )

    reasons = [
        f"Average score is {avg:.1f}% (target: {target_score:.0f}%), placed in ML cluster '{cluster}'",
    ]
    if slope < -0.5:
        reasons.append(f"LinearRegression trend shows a decline of {slope:+.1f} pts/quiz")
    elif slope > 0.5:
        reasons.append(f"LinearRegression trend is positive ({slope:+.1f} pts/quiz), keep momentum")
    else:
        reasons.append("recent quiz scores are flat")

    if days >= 4:
        reasons.append(f"not quizzed for {days} days (spaced-repetition due)")

    if weak_topics:
        reasons.append(f"lowest-scoring topics: {', '.join(weak_topics[:2])}")

    return f"Priority {priority:.0f}/100 — " + "; ".join(reasons) + "."


def generate_recommendations(
    subject_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    profile: Dict[str, Any],
    use_external_llm: bool = False,
) -> Dict[str, Any]:
    """Generate ranked personalized study recommendations from ML metrics and rules."""
    target_score = float(profile.get("target_score", 85.0))
    recommendations: List[Dict[str, Any]] = []

    if subject_df.empty:
        return {
            "next_subject": None,
            "recommendations": [],
            "mode_info": get_ai_mode_info(),
        }

    # subject_df is already sorted descending by priority_score
    for idx, row in subject_df.iterrows():
        subj = row["subject"]
        subj_topics = topic_df[topic_df["subject"] == subj] if not topic_df.empty else pd.DataFrame()
        weak_topic_rows = (
            subj_topics[subj_topics["needs_revision"]]
            .sort_values(by=["avg_score"], ascending=True, na_position="last")
            if not subj_topics.empty
            else pd.DataFrame()
        )
        weak_topics = weak_topic_rows["topic"].tolist() if not weak_topic_rows.empty else []

        avg_val = None if pd.isna(row["avg_score"]) else float(row["avg_score"])
        rule_out = _rule_based_strategy(
            subject=subj,
            avg_score=avg_val,
            trend_slope=float(row["trend_slope"]),
            weak_topics=weak_topics,
            days_since_last=int(row["days_since_last"]),
        )
        why = _build_explanation(row, weak_topics, target_score)

        source_tag = "Scikit-learn Priority + Rule-Based Pedagogy"
        llm_tip = None
        if use_external_llm and idx == 0 and (OPENAI_API_KEY or GEMINI_API_KEY):
            prompt = (
                f"Student in {profile.get('grade_class', 'High School')} has {subj} average "
                f"{avg_val if avg_val is not None else 'N/A'}%, trend {row['trend_slope']} pts/quiz, "
                f"weak topics: {', '.join(weak_topics[:2]) or 'general concepts'}. Suggest a focused study action."
            )
            llm_tip = _fetch_optional_llm_tip(prompt)
            if llm_tip:
                source_tag = "Scikit-learn Priority + External LLM Coach"

        recommendations.append(
            {
                "rank": len(recommendations) + 1,
                "subject": subj,
                "priority_score": float(row["priority_score"]),
                "avg_score": avg_val,
                "trend_slope": float(row["trend_slope"]),
                "predicted_next": None if pd.isna(row["predicted_next"]) else float(row["predicted_next"]),
                "strength_tier": row["strength_tier"],
                "ml_cluster": row["ml_cluster"],
                "days_since_last": int(row["days_since_last"]),
                "focus_topics": weak_topics[:3],
                "action_title": rule_out["action_title"],
                "study_strategy": llm_tip if llm_tip else rule_out["study_strategy"],
                "why_recommended": why,
                "source_tag": source_tag,
            }
        )

    return {
        "next_subject": recommendations[0] if recommendations else None,
        "recommendations": recommendations,
        "mode_info": get_ai_mode_info(),
    }


def generate_progress_feedback(summary: Dict[str, Any], subject_df: pd.DataFrame) -> Dict[str, str]:
    """Provide truthful, encouraging feedback grounded in actual progress metrics."""
    delta = summary.get("improvement_delta", 0.0)
    overall = summary.get("overall_avg", 0.0)
    streak = summary.get("streak_days", 0)
    total_quizzes = summary.get("total_quizzes", 0)

    if total_quizzes == 0:
        return {
            "headline": "Ready to start your learning journey!",
            "message": "Log your first quiz score or take an AI Quiz to unlock personalized ML trends and feedback.",
            "tone": "info",
        }

    strongest = (
        subject_df.dropna(subset=["avg_score"]).sort_values("avg_score", ascending=False).iloc[0]["subject"]
        if not subject_df.dropna(subset=["avg_score"]).empty
        else "your active subjects"
    )
    weakest = (
        subject_df.dropna(subset=["avg_score"]).sort_values("avg_score", ascending=True).iloc[0]["subject"]
        if not subject_df.dropna(subset=["avg_score"]).empty
        else "priority topics"
    )

    if delta >= 4.0:
        headline = f"Great momentum! Your recent quiz average improved by +{delta:.1f}%."
        msg = (
            f"Your consistency ({streak}-day streak) is paying off—your overall average stands at {overall:.1f}%. "
            f"Keep riding your strong form in {strongest} while dedicating extra revision blocks to {weakest}."
        )
        tone = "success"
    elif delta >= 0.0:
        headline = f"Steady progress at {overall:.1f}% overall average ({delta:+.1f}% recent shift)."
        msg = (
            f"You are performing well in {strongest}. Shifting 20–30 extra minutes per day toward "
            f"{weakest} will accelerate your overall score growth."
        )
        tone = "info"
    else:
        headline = f"Time to refocus—recent scores dipped by {delta:.1f}%."
        msg = (
            f"Dips are normal when tackling harder topics! Your strength in {strongest} shows your capability; "
            f"use targeted revision and short active-recall quizzes in {weakest} to bounce back."
        )
        tone = "warning"

    return {"headline": headline, "message": msg, "tone": tone}
