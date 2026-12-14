"""Personalized daily and weekly study timetable generator weighted by ML subject priority."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List

import pandas as pd

from data_manager import get_topics_for_subject

DAYS_OF_WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _format_time(minutes_from_midnight: int) -> str:
    """Format integer minutes from midnight as 12-hour clock string (e.g., 04:15 PM)."""
    total = minutes_from_midnight % (24 * 60)
    dt = datetime(2026, 1, 1) + timedelta(minutes=total)
    return dt.strftime("%I:%M %p")


def _select_activity(strength_tier: str, slot_idx: int) -> str:
    """Choose an evidence-based study activity suited to the subject's strength tier."""
    if strength_tier == "Needs Attention":
        return ["Concept Revision & Notes", "Guided Practice Problems", "Error Log & Active Recall"][slot_idx % 3]
    if strength_tier == "Moderate":
        return ["Targeted Problem Solving", "Topic Flashcards & Recall", "Timed Practice Quiz"][slot_idx % 3]
    return ["Quick Spaced Recall", "Mixed Practice Drill"][slot_idx % 2]


def _build_weighted_subject_queue(
    subject_df: pd.DataFrame,
    num_blocks: int,
) -> List[Dict[str, Any]]:
    """Allocate study blocks proportionally to priority_score while covering active subjects."""
    if subject_df.empty or num_blocks <= 0:
        return []

    df = subject_df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    weights = df["priority_score"].to_numpy(dtype=float)
    weights = weights / weights.sum()

    # Initial proportional counts
    raw_counts = weights * num_blocks
    counts = [int(x) for x in raw_counts]
    remainders = [raw_counts[i] - counts[i] for i in range(len(df))]

    # Ensure top-priority weak subjects get at least 1 block if available
    deficit = num_blocks - sum(counts)
    order = sorted(range(len(df)), key=lambda i: (remainders[i], df.loc[i, "priority_score"]), reverse=True)
    for idx in order[:deficit]:
        counts[idx] += 1

    # Guarantee highest-priority subject is never 0
    if sum(counts) > 0 and counts[0] == 0:
        max_idx = max(range(len(counts)), key=lambda i: counts[i])
        if counts[max_idx] > 1:
            counts[max_idx] -= 1
            counts[0] += 1

    queue: List[Dict[str, Any]] = []
    # Interleave subjects starting with highest priority so consecutive blocks vary when possible
    remaining = list(counts)
    while sum(remaining) > 0:
        for i in range(len(df)):
            if remaining[i] > 0:
                row = df.iloc[i]
                queue.append(
                    {
                        "subject": row["subject"],
                        "priority_score": float(row["priority_score"]),
                        "strength_tier": row["strength_tier"],
                    }
                )
                remaining[i] -= 1
    return queue


def generate_study_plan(
    daily_hours: float,
    subject_df: pd.DataFrame,
    topic_df: pd.DataFrame,
    start_hour: int = 16,
    session_minutes: int = 45,
    break_minutes: int = 10,
) -> Dict[str, Any]:
    """Generate a personalized daily timetable (with breaks) and 7-day weekly plan."""
    daily_hours = max(0.5, min(12.0, float(daily_hours)))
    total_study_minutes = int(round(daily_hours * 60))

    # Determine number of study blocks fitting the requested study hours
    num_blocks = max(1, round(total_study_minutes / session_minutes))
    block_durations: List[int] = []
    remaining_mins = total_study_minutes
    for idx in range(num_blocks):
        if idx == num_blocks - 1:
            dur = max(20, remaining_mins)
        else:
            dur = min(session_minutes, max(20, remaining_mins - 20 * (num_blocks - idx - 1)))
        block_durations.append(dur)
        remaining_mins -= dur

    subject_queue = _build_weighted_subject_queue(subject_df, len(block_durations))

    # Map each subject to its weakest / unassessed topics first
    subject_topics_map: Dict[str, List[str]] = {}
    for item in subject_queue:
        subj = item["subject"]
        if subj not in subject_topics_map:
            sub_t = topic_df[topic_df["subject"] == subj] if not topic_df.empty else pd.DataFrame()
            if not sub_t.empty:
                ordered_topics = (
                    sub_t.sort_values(by=["needs_revision", "avg_score"], ascending=[False, True], na_position="last")[
                        "topic"
                    ]
                    .tolist()
                )
            else:
                ordered_topics = get_topics_for_subject(subj)
            subject_topics_map[subj] = ordered_topics

    topic_cursor: Dict[str, int] = {s: 0 for s in subject_topics_map}
    current_minute = int(start_hour) * 60
    daily_tasks: List[Dict[str, Any]] = []

    for idx, (dur, subj_info) in enumerate(zip(block_durations, subject_queue)):
        subj = subj_info["subject"]
        topics = subject_topics_map.get(subj) or get_topics_for_subject(subj)
        t_idx = topic_cursor.get(subj, 0) % len(topics)
        topic = topics[t_idx]
        topic_cursor[subj] = t_idx + 1

        start_str = _format_time(current_minute)
        end_str = _format_time(current_minute + dur)
        priority = subj_info["priority_score"]
        priority_label = "High Priority" if priority >= 60 else ("Medium Priority" if priority >= 35 else "Maintenance")

        daily_tasks.append(
            {
                "task_id": f"TASK-{uuid.uuid4().hex[:6].upper()}",
                "time_slot": f"{start_str} - {end_str}",
                "subject": subj,
                "topic": topic,
                "activity_type": _select_activity(subj_info["strength_tier"], idx),
                "duration_minutes": int(dur),
                "priority_label": priority_label,
                "is_break": False,
                "completed": False,
                "logged_session_id": "",
            }
        )
        current_minute += dur

        # Insert short restorative break between study blocks
        if idx < len(block_durations) - 1 and break_minutes > 0:
            b_start = _format_time(current_minute)
            b_end = _format_time(current_minute + break_minutes)
            daily_tasks.append(
                {
                    "task_id": f"BRK-{uuid.uuid4().hex[:5].upper()}",
                    "time_slot": f"{b_start} - {b_end}",
                    "subject": "Short Break",
                    "topic": "Stretch, hydrate & rest eyes",
                    "activity_type": "Restorative Break",
                    "duration_minutes": int(break_minutes),
                    "priority_label": "Break",
                    "is_break": True,
                    "completed": False,
                    "logged_session_id": "",
                }
            )
            current_minute += break_minutes

    # Build 7-day weekly timetable rotating across subjects with heavier weight on weaker ones
    weekly_plan: Dict[str, List[Dict[str, Any]]] = {}
    weekly_queue = _build_weighted_subject_queue(subject_df, max(7, len(block_durations) * 7))
    q_idx = 0
    for day_idx, day_name in enumerate(DAYS_OF_WEEK):
        day_slots: List[Dict[str, Any]] = []
        # Sunday is slightly lighter consolidation & AI quiz check
        day_blocks = max(1, len(block_durations) - 1) if day_name == "Sunday" else len(block_durations)
        for b_idx in range(day_blocks):
            info = weekly_queue[q_idx % len(weekly_queue)]
            q_idx += 1
            subj = info["subject"]
            topics = subject_topics_map.get(subj) or get_topics_for_subject(subj)
            topic = topics[(day_idx + b_idx) % len(topics)]
            activity = (
                "Weekly AI Quiz & Review"
                if (day_name == "Sunday" and b_idx == day_blocks - 1)
                else _select_activity(info["strength_tier"], day_idx + b_idx)
            )
            day_slots.append(
                {
                    "subject": subj,
                    "topic": topic,
                    "duration_minutes": block_durations[min(b_idx, len(block_durations) - 1)],
                    "activity": activity,
                    "priority_score": info["priority_score"],
                }
            )
        weekly_plan[day_name] = day_slots

    return {
        "daily_hours": round(daily_hours, 2),
        "start_hour": int(start_hour),
        "session_minutes": int(session_minutes),
        "break_minutes": int(break_minutes),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "daily_tasks": daily_tasks,
        "weekly_plan": weekly_plan,
    }
