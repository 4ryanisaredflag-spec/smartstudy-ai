"""SmartStudy AI – Your Personal AI Learning Assistant (Streamlit Web Application)."""

from __future__ import annotations

from datetime import date, datetime
import uuid

import pandas as pd
import streamlit as st

import data_manager
from config import DEFAULT_SUBJECTS, GEMINI_API_KEY, OPENAI_API_KEY, SUBJECT_TOPICS
from data_manager import (
    SESSION_COLUMNS,
    add_quiz_result,
    add_study_session,
    get_topics_for_subject,
    initialize_data_if_missing,
    load_profile,
    load_quiz_results,
    load_study_plan,
    load_study_sessions,
    reset_to_sample_data,
    save_profile,
    save_study_plan,
    validate_profile,
    validate_quiz_entry,
)
from ml_analyzer import compute_overall_summary, compute_subject_metrics, compute_topic_metrics
from quiz_engine import evaluate_quiz, generate_quiz
from recommender import generate_progress_feedback, generate_recommendations, get_ai_mode_info
from study_planner import DAYS_OF_WEEK, generate_study_plan
from ui_components import (
    inject_custom_css,
    previous_vs_recent_chart,
    quiz_trend_chart,
    render_kpi_card,
    study_hours_chart,
    subject_performance_bar,
    subject_radar_chart,
    topic_weakness_chart,
)

# ---------------------------------------------------------------------------
# Page Setup & Initial State
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SmartStudy AI – Personal Learning Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()
initialize_data_if_missing()

PAGES = [
    "🏠 Dashboard",
    "📊 Performance Analysis",
    "🤖 AI Study Recommendations",
    "🗓️ Smart Study Planner",
    "📝 AI Quiz Generator",
    "📈 Progress Tracking",
    "👤 Student Profile",
]

if "nav_page" not in st.session_state:
    st.session_state.nav_page = PAGES[0]


def navigate_to(page_name: str) -> None:
    """Switch active page cleanly across rerun."""
    st.session_state.nav_page = page_name


# Load persisted data & compute fresh analytics on each run
profile = load_profile()
quiz_df = load_quiz_results()
sessions_df = load_study_sessions()
study_plan = load_study_plan()

active_subjects = profile.get("subjects", DEFAULT_SUBJECTS)
subject_df = compute_subject_metrics(quiz_df, active_subjects, sessions_df)
topic_df = compute_topic_metrics(quiz_df, active_subjects)
summary = compute_overall_summary(quiz_df, sessions_df, profile)
ai_mode = get_ai_mode_info()
has_external_key = bool(OPENAI_API_KEY or GEMINI_API_KEY)


# ---------------------------------------------------------------------------
# Sidebar Navigation & Student Snapshot
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.35rem;font-weight:800;background:linear-gradient(90deg,#2563EB,#7C3AED);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                🎓 SmartStudy AI
            </div>
            <div style="font-size:0.82rem;color:#475569;margin-top:0.15rem;">
                Personal AI Learning Assistant
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="info-card" style="padding:0.85rem 1rem;margin-bottom:0.8rem;">
            <div style="font-weight:700;font-size:0.98rem;color:#0F172A;">{profile['name']}</div>
            <div style="font-size:0.8rem;color:#475569;margin-bottom:0.45rem;">{profile['grade_class']}</div>
            <span class="badge badge-blue">🔥 {summary['streak_days']}-day streak</span>
            <span class="badge badge-purple">Avg {summary['overall_avg']:.1f}%</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.nav_page),
        label_visibility="collapsed",
    )
    if selected_page != st.session_state.nav_page:
        st.session_state.nav_page = selected_page

    st.divider()
    st.caption(f"**AI Engine:** {ai_mode['mode']}")

    with st.expander("⚙️ Demo & Data Controls", expanded=False):
        st.caption("Reset files back to the built-in school Capstone demo dataset.")
        if st.button("Reset Sample Data", width="stretch"):
            reset_to_sample_data()
            for key in ["active_quiz", "quiz_eval", "quiz_saved"]:
                st.session_state.pop(key, None)
            st.success("Sample data restored!")
            st.rerun()


page = st.session_state.nav_page


# ---------------------------------------------------------------------------
# Helper: Remove or add study session when toggling planner checkboxes
# ---------------------------------------------------------------------------
def _toggle_task_completion(task: dict, new_state: bool) -> None:
    """Sync planner task completion with study_sessions.csv."""
    if new_state and not task.get("logged_session_id"):
        row = add_study_session(
            subject=task["subject"],
            topic=task["topic"],
            duration_minutes=int(task["duration_minutes"]),
            activity_type=task.get("activity_type", "Planned Study"),
            session_date=date.today(),
            completed=True,
        )
        task["logged_session_id"] = row["session_id"]
    elif not new_state and task.get("logged_session_id"):
        sid = task["logged_session_id"]
        df_s = load_study_sessions()
        if not df_s.empty and "session_id" in df_s.columns:
            df_s = df_s[df_s["session_id"] != sid]
            clean = df_s[SESSION_COLUMNS] if not df_s.empty else pd.DataFrame(columns=SESSION_COLUMNS)
            clean.to_csv(data_manager.STUDY_SESSIONS_FILE, index=False)
        task["logged_session_id"] = ""
    task["completed"] = new_state


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "🏠 Dashboard":
    st.markdown(
        f"""
        <div class="hero-card">
            <h2>Welcome back, {profile['name']}! 👋</h2>
            <p><b>{profile['grade_class']}</b> · Goal: {profile['academic_goals']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card(
            "Total Study Hours",
            f"{summary['total_study_hours']:.1f} hrs",
            f"{summary['weekly_study_hours']:.1f} hrs in last 7 days",
            accent="blue",
        )
    with col2:
        delta_sign = "+" if summary["improvement_delta"] >= 0 else ""
        render_kpi_card(
            "Quiz Performance",
            f"{summary['overall_avg']:.1f}%",
            f"{delta_sign}{summary['improvement_delta']:.1f}% recent shift ({summary['total_quizzes']} quizzes)",
            accent="purple",
        )
    with col3:
        render_kpi_card(
            "Learning Progress",
            f"{summary['learning_progress_pct']:.0f}%",
            f"Target score: {summary['target_score']:.0f}%",
            accent="blue",
        )
    with col4:
        render_kpi_card(
            "Study Consistency",
            f"{summary['streak_days']} Days",
            f"{summary['completed_sessions']} completed study sessions",
            accent="purple",
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # Daily Study Progress Tracker + Quick Focus Recommendation
    left_col, right_col = st.columns([1.25, 1.0])

    with left_col:
        st.subheader("⏱️ Daily Study Progress Tracker")
        today_hrs = summary["today_study_hours"]
        goal_hrs = summary["daily_goal_hours"]
        goal_pct = summary["daily_goal_pct"]

        st.markdown(
            f"""
            <div class="info-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                    <span style="font-weight:600;">Today's Completed Study Time</span>
                    <span class="badge badge-blue">{today_hrs:.2f} / {goal_hrs:.1f} hrs ({goal_pct:.0f}%)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, goal_pct / 100.0))

        # Show today's planned tasks summary if generated
        daily_tasks = [t for t in study_plan.get("daily_tasks", []) if not t.get("is_break")]
        if daily_tasks:
            done_count = sum(1 for t in daily_tasks if t.get("completed"))
            st.caption(
                f"Active Study Plan: **{done_count}/{len(daily_tasks)}** study blocks completed today "
                f"(generated {study_plan.get('generated_at', 'recently')})."
            )
        else:
            st.caption("No daily timetable generated yet — visit **Smart Study Planner** to create today's schedule.")

        with st.expander("➕ Quick Log Completed Study Time"):
            with st.form("quick_study_log"):
                qc1, qc2, qc3 = st.columns(3)
                q_subj = qc1.selectbox("Subject", active_subjects)
                q_topic = qc2.selectbox("Topic", get_topics_for_subject(q_subj))
                q_mins = qc3.number_input("Minutes", min_value=10, max_value=240, value=30, step=5)
                if st.form_submit_button("Log Study Session", type="primary"):
                    add_study_session(q_subj, q_topic, int(q_mins), "Focused Study", date.today(), True)
                    st.success(f"Logged {int(q_mins)} mins for {q_subj} ({q_topic})!")
                    st.rerun()

    with right_col:
        st.subheader("🎯 AI Next Best Action")
        rec_bundle = generate_recommendations(subject_df, topic_df, profile, use_external_llm=False)
        top_rec = rec_bundle.get("next_subject")
        if top_rec:
            avg_txt = f"{top_rec['avg_score']:.1f}%" if top_rec["avg_score"] is not None else "Not tested yet"
            topics_txt = ", ".join(top_rec["focus_topics"][:2]) if top_rec["focus_topics"] else "Core concepts"
            st.markdown(
                f"""
                <div class="priority-card">
                    <span class="badge badge-purple">Priority {top_rec['priority_score']:.0f}/100</span>
                    <span class="badge badge-blue">{top_rec['ml_cluster']}</span>
                    <h4 style="margin:0.55rem 0 0.25rem 0;color:#0F172A;">Study Next: {top_rec['subject']} ({avg_txt})</h4>
                    <div style="font-size:0.9rem;color:#334155;margin-bottom:0.45rem;">
                        <b>Focus Topics:</b> {topics_txt}
                    </div>
                    <div style="font-size:0.86rem;color:#475569;">{top_rec['study_strategy']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            with b1:
                st.button(
                    f"Take {top_rec['subject']} Quiz",
                    type="primary",
                    width="stretch",
                    on_click=navigate_to,
                    args=("📝 AI Quiz Generator",),
                )
            with b2:
                st.button(
                    "Open Study Planner",
                    width="stretch",
                    on_click=navigate_to,
                    args=("🗓️ Smart Study Planner",),
                )

    st.divider()
    c_chart1, c_chart2 = st.columns([1.2, 1.0])
    with c_chart1:
        st.plotly_chart(
            subject_performance_bar(subject_df, target_score=float(profile.get("target_score", 85.0))),
            width="stretch",
        )
    with c_chart2:
        st.plotly_chart(subject_radar_chart(subject_df), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: STUDENT PERFORMANCE ANALYSIS
# ---------------------------------------------------------------------------
elif page == "📊 Performance Analysis":
    st.markdown(
        """
        <div class="hero-card">
            <h2>📊 Student Performance Analysis</h2>
            <p>Log quiz or exam scores, identify strong vs. weak subjects, pinpoint revision topics, and inspect ML trend forecasts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("➕ Enter New Marks / Quiz Score", expanded=True):
        with st.form("add_score_form", clear_on_submit=True):
            f1, f2, f3 = st.columns(3)
            in_subject = f1.selectbox("Subject", active_subjects)
            available_topics = get_topics_for_subject(in_subject) + ["Custom Topic..."]
            chosen_topic = f2.selectbox("Topic", available_topics)
            custom_topic = f3.text_input("Custom Topic Name (if selected)", placeholder="e.g., Electrostatics")

            f4, f5, f6, f7 = st.columns(4)
            in_score = f4.number_input("Marks Obtained", min_value=0.0, max_value=500.0, value=16.0, step=0.5)
            in_max = f5.number_input("Maximum Marks", min_value=1.0, max_value=500.0, value=20.0, step=1.0)
            in_date = f6.date_input("Assessment Date", value=date.today(), max_value=date.today())
            in_dur = f7.number_input("Duration (mins)", min_value=1, max_value=300, value=20, step=5)

            submitted = st.form_submit_button("Analyze & Save Score", type="primary")
            if submitted:
                final_topic = custom_topic.strip() if chosen_topic == "Custom Topic..." else chosen_topic
                ok, err = validate_quiz_entry(in_subject, final_topic, in_score, in_max, in_date, int(in_dur))
                if not ok:
                    st.error(err)
                else:
                    new_rec = add_quiz_result(
                        subject=in_subject,
                        topic=final_topic,
                        score=in_score,
                        max_score=in_max,
                        quiz_date=in_date,
                        source="Manual Entry",
                        duration_minutes=int(in_dur),
                    )
                    st.success(
                        f"Saved {in_subject} ({final_topic}): {new_rec['score']:g}/{new_rec['max_score']:g} "
                        f"({new_rec['percentage']:.1f}%). Analytics updated!"
                    )
                    st.rerun()

    # Strong, Moderate, Weak Subject Summary Cards
    strong_subjs = subject_df[subject_df["strength_tier"] == "Strong"]["subject"].tolist()
    mod_subjs = subject_df[subject_df["strength_tier"] == "Moderate"]["subject"].tolist()
    weak_subjs = subject_df[subject_df["strength_tier"] == "Needs Attention"]["subject"].tolist()

    s1, s2, s3 = st.columns(3)
    with s1:
        render_kpi_card(
            "Strong Subjects (≥ 80%)",
            ", ".join(strong_subjs) if strong_subjs else "None yet",
            "Maintain with light weekly spaced recall",
            accent="blue",
        )
    with s2:
        render_kpi_card(
            "Developing Subjects (65–79%)",
            ", ".join(mod_subjs) if mod_subjs else "None",
            "Targeted problem drills can lift to 80%+",
            accent="purple",
        )
    with s3:
        render_kpi_card(
            "Weak / Priority Subjects (< 65%)",
            ", ".join(weak_subjs) if weak_subjs else "None — Great job!",
            "Needs immediate concept review & extra hours",
            accent="blue",
        )

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # Subject Analytics Table with Scikit-learn outputs
    st.subheader("Subject-Wise Statistical & Scikit-learn Trend Table")
    display_subj = subject_df[
        [
            "subject",
            "quiz_count",
            "avg_score",
            "latest_score",
            "trend_slope",
            "predicted_next",
            "strength_tier",
            "ml_cluster",
            "priority_score",
        ]
    ].rename(
        columns={
            "subject": "Subject",
            "quiz_count": "Quizzes",
            "avg_score": "Avg (%)",
            "latest_score": "Latest (%)",
            "trend_slope": "ML Slope (pts/quiz)",
            "predicted_next": "Predicted Next (%)",
            "strength_tier": "Strength Tier",
            "ml_cluster": "KMeans Cluster",
            "priority_score": "Priority (0-100)",
        }
    )
    st.dataframe(display_subj, width="stretch", hide_index=True)

    c1, c2 = st.columns([1.05, 1.0])
    with c1:
        st.plotly_chart(topic_weakness_chart(topic_df), width="stretch")
    with c2:
        st.plotly_chart(quiz_trend_chart(quiz_df), width="stretch")

    # Topics needing revision breakdown
    st.subheader("📌 Topics Flagged for Revision")
    rev_topics = topic_df[topic_df["needs_revision"]]
    if rev_topics.empty:
        st.success("Every assessed topic is currently at or above 70%! Keep practicing to stay sharp.")
    else:
        st.dataframe(
            rev_topics[["subject", "topic", "attempts", "avg_score", "latest_score", "status", "last_practiced"]].rename(
                columns={
                    "subject": "Subject",
                    "topic": "Topic",
                    "attempts": "Attempts",
                    "avg_score": "Avg (%)",
                    "latest_score": "Latest (%)",
                    "status": "Status",
                    "last_practiced": "Last Practiced",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("📄 View Complete Quiz & Marks History"):
        if quiz_df.empty:
            st.info("No quiz records yet.")
        else:
            st.dataframe(
                quiz_df.sort_values("date_dt", ascending=False)[
                    ["date", "subject", "topic", "score", "max_score", "percentage", "source"]
                ],
                width="stretch",
                hide_index=True,
            )


# ---------------------------------------------------------------------------
# PAGE 3: AI PERSONALIZED STUDY RECOMMENDATIONS
# ---------------------------------------------------------------------------
elif page == "🤖 AI Study Recommendations":
    st.markdown(
        """
        <div class="hero-card">
            <h2>🤖 AI Personalized Study Recommendations</h2>
            <p>Transparent hybrid intelligence combining Scikit-learn performance modeling with pedagogical study rules.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        f"**Active AI Transparency Notice — {ai_mode['mode']}:** {ai_mode['detail']}"
    )

    use_llm = False
    if has_external_key:
        use_llm = st.toggle("Enhance top recommendation with External LLM Study Coach", value=True)
    else:
        st.caption(
            "Running in 100% offline fallback mode (no `OPENAI_API_KEY` or `GEMINI_API_KEY` set in environment). "
            "All priority rankings and predictions are genuinely computed locally using Scikit-learn."
        )

    rec_bundle = generate_recommendations(subject_df, topic_df, profile, use_external_llm=use_llm)
    recs = rec_bundle["recommendations"]

    if not recs:
        st.warning("Add active subjects or quiz scores to generate recommendations.")
    else:
        top = recs[0]
        avg_label = f"{top['avg_score']:.1f}%" if top["avg_score"] is not None else "Unassessed"
        pred_label = f"{top['predicted_next']:.1f}%" if top["predicted_next"] is not None else "N/A"
        focus_list = ", ".join(top["focus_topics"]) if top["focus_topics"] else "Foundational topics"

        st.subheader("🥇 Top Recommended Subject to Study Next")
        st.markdown(
            f"""
            <div class="priority-card">
                <span class="badge badge-purple">Rank #1 · Priority {top['priority_score']:.0f}/100</span>
                <span class="badge badge-blue">ML Cluster: {top['ml_cluster']}</span>
                <span class="badge badge-green">{top['source_tag']}</span>
                <h3 style="margin:0.6rem 0 0.25rem 0;color:#0F172A;">{top['subject']} — {top['action_title']}</h3>
                <p style="margin:0.2rem 0 0.5rem 0;color:#334155;">
                    <b>Current Avg:</b> {avg_label} &nbsp;|&nbsp;
                    <b>ML Trend Slope:</b> {top['trend_slope']:+.2f} pts/quiz &nbsp;|&nbsp;
                    <b>ML Next-Quiz Forecast:</b> {pred_label}
                </p>
                <p style="margin:0.25rem 0;color:#1E293B;"><b>Priority Topics:</b> {focus_list}</p>
                <p style="margin:0.4rem 0;color:#0F172A;"><b>Recommended Strategy:</b> {top['study_strategy']}</p>
                <p style="margin:0.4rem 0 0 0;font-size:0.86rem;color:#475569;">
                    <b>Why this recommendation?</b> {top['why_recommended']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("📋 Full Personalized Subject Roadmap")
        for r in recs:
            tier_badge = (
                "badge-red"
                if r["strength_tier"] == "Needs Attention"
                else ("badge-amber" if r["strength_tier"] == "Moderate" else "badge-green")
            )
            avg_txt = f"{r['avg_score']:.1f}%" if r["avg_score"] is not None else "No quizzes"
            topics_txt = ", ".join(r["focus_topics"]) if r["focus_topics"] else "General revision"
            st.markdown(
                f"""
                <div class="info-card">
                    <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.4rem;">
                        <div>
                            <span class="badge badge-blue">#{r['rank']} {r['subject']}</span>
                            <span class="badge {tier_badge}">{r['strength_tier']} ({avg_txt})</span>
                            <span class="badge badge-purple">{r['ml_cluster']}</span>
                        </div>
                        <div style="font-size:0.82rem;color:#64748B;font-weight:600;">
                            Priority Score: {r['priority_score']:.0f}/100
                        </div>
                    </div>
                    <div style="font-weight:700;margin-top:0.55rem;color:#0F172A;">{r['action_title']}</div>
                    <div style="font-size:0.9rem;color:#334155;margin-top:0.25rem;"><b>Focus Topics:</b> {topics_txt}</div>
                    <div style="font-size:0.9rem;color:#1E293B;margin-top:0.35rem;">{r['study_strategy']}</div>
                    <div style="font-size:0.83rem;color:#475569;margin-top:0.45rem;border-top:1px solid #E2E8F0;padding-top:0.4rem;">
                        <b>Why recommended:</b> {r['why_recommended']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("🔬 How the ML & Rule-Based Engine Works (For Capstone Demo)"):
            st.markdown(
                """
                1. **Scikit-learn `LinearRegression`**: Fits a regression line over each subject's chronological quiz scores to estimate improvement velocity (`pts/quiz`) and forecast the next score.
                2. **Scikit-learn `StandardScaler` + `KMeans`**: Groups assessed subjects into 3 mastery clusters (*High Mastery*, *Developing*, *Priority Focus*) using average score, trend slope, and study recency.
                3. **Composite Priority Index (0–100)**: Combines score gap below 85%, negative slope penalty, and days since last assessment.
                4. **Rule-Based Pedagogical Layer**: Translates each subject's metrics and weakest topics into concrete study actions (e.g., error logs, worked examples, spaced repetition).
                """
            )


# ---------------------------------------------------------------------------
# PAGE 4: SMART STUDY PLANNER
# ---------------------------------------------------------------------------
elif page == "🗓️ Smart Study Planner":
    st.markdown(
        """
        <div class="hero-card">
            <h2>🗓️ Smart Study Planner</h2>
            <p>Generate an adaptive daily and weekly timetable that allocates more revision time to weaker subjects and includes restorative breaks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("planner_config_form"):
        pc1, pc2, pc3, pc4 = st.columns(4)
        avail_hours = pc1.slider(
            "Available Daily Study Hours",
            min_value=1.0,
            max_value=8.0,
            value=float(study_plan.get("daily_hours", profile.get("daily_goal_hours", 3.5))),
            step=0.5,
        )
        start_hr = pc2.selectbox(
            "Study Start Time",
            options=[6, 7, 8, 9, 14, 15, 16, 17, 18, 19],
            index=6,
            format_func=lambda h: datetime(2026, 1, 1, h).strftime("%I:%M %p"),
        )
        block_len = pc3.selectbox("Session Length (mins)", options=[30, 45, 50, 60], index=1)
        break_len = pc4.selectbox("Break Between Sessions (mins)", options=[5, 10, 15], index=1)

        if st.form_submit_button("✨ Generate Personalized Daily & Weekly Timetable", type="primary"):
            new_plan = generate_study_plan(
                daily_hours=avail_hours,
                subject_df=subject_df,
                topic_df=topic_df,
                start_hour=int(start_hr),
                session_minutes=int(block_len),
                break_minutes=int(break_len),
            )
            save_study_plan(new_plan)
            study_plan = new_plan
            st.success("Personalized timetable generated! Weaker subjects received extra study blocks.")
            st.rerun()

    daily_tasks = study_plan.get("daily_tasks", [])
    weekly_plan = study_plan.get("weekly_plan", {})

    if not daily_tasks:
        st.info("Click **Generate Personalized Daily & Weekly Timetable** above to build your adaptive schedule.")
    else:
        tab_daily, tab_weekly = st.tabs(["📅 Today's Interactive Timetable", "🗓️ 7-Day Weekly Timetable"])

        with tab_daily:
            study_only = [t for t in daily_tasks if not t.get("is_break")]
            done_tasks = [t for t in study_only if t.get("completed")]
            completion_ratio = len(done_tasks) / max(1, len(study_only))
            completed_mins = sum(int(t["duration_minutes"]) for t in done_tasks)
            planned_mins = sum(int(t["duration_minutes"]) for t in study_only)

            m1, m2 = st.columns([2, 1])
            with m1:
                st.markdown(f"**Daily Plan Progress:** {len(done_tasks)}/{len(study_only)} study sessions completed ({completed_mins}/{planned_mins} mins)")
                st.progress(completion_ratio)
            with m2:
                st.caption(f"Last generated: {study_plan.get('generated_at', 'N/A')}")

            st.markdown("Check off tasks below as you finish them—your study hours and dashboard progress update automatically:")
            changed = False
            for idx, task in enumerate(daily_tasks):
                if task.get("is_break"):
                    st.markdown(
                        f"""
                        <div style="background:#F5F3FF;border-left:4px solid #7C3AED;border-radius:8px;
                                    padding:0.45rem 0.9rem;margin:0.35rem 0;font-size:0.86rem;color:#5B21B6;">
                            ☕ <b>{task['time_slot']}</b> — <b>{task['subject']}</b> ({task['duration_minutes']} min): {task['topic']}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    continue

                p_badge = (
                    "badge-red"
                    if task["priority_label"] == "High Priority"
                    else ("badge-amber" if task["priority_label"] == "Medium Priority" else "badge-green")
                )
                c_chk, c_body = st.columns([0.08, 0.92])
                with c_chk:
                    checked = st.checkbox(
                        "Done",
                        value=bool(task.get("completed", False)),
                        key=f"plan_chk_{task['task_id']}_{idx}",
                        label_visibility="collapsed",
                    )
                with c_body:
                    strike = "text-decoration:line-through;opacity:0.65;" if checked else ""
                    st.markdown(
                        f"""
                        <div class="info-card" style="padding:0.7rem 1rem;margin-bottom:0.4rem;{strike}">
                            <span class="badge badge-blue">🕒 {task['time_slot']}</span>
                            <span class="badge {p_badge}">{task['priority_label']}</span>
                            <span class="badge badge-purple">{task['duration_minutes']} min</span>
                            <div style="font-weight:700;margin-top:0.3rem;color:#0F172A;">
                                {task['subject']} — {task['topic']}
                            </div>
                            <div style="font-size:0.85rem;color:#475569;">Activity: {task['activity_type']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                if checked != bool(task.get("completed", False)):
                    _toggle_task_completion(task, checked)
                    changed = True

            if changed:
                save_study_plan(study_plan)
                st.rerun()

        with tab_weekly:
            if not weekly_plan:
                st.info("Generate a timetable to view your 7-day weekly plan.")
            else:
                # Subject allocation summary across the week
                alloc_counts = {}
                for day_slots in weekly_plan.values():
                    for slot in day_slots:
                        alloc_counts[slot["subject"]] = alloc_counts.get(slot["subject"], 0) + slot["duration_minutes"]
                alloc_df = pd.DataFrame(
                    [{"Subject": k, "Weekly Minutes": v, "Weekly Hours": round(v / 60.0, 1)} for k, v in alloc_counts.items()]
                ).sort_values("Weekly Minutes", ascending=False)
                st.caption("Weekly time allocation prioritizes weaker subjects automatically:")
                st.dataframe(alloc_df, width="stretch", hide_index=True)

                for day_name in DAYS_OF_WEEK:
                    slots = weekly_plan.get(day_name, [])
                    with st.expander(f"📆 {day_name} ({len(slots)} study blocks)", expanded=(day_name in ["Monday", "Tuesday"])):
                        if not slots:
                            st.write("Rest day")
                        else:
                            day_tbl = pd.DataFrame(slots)[["subject", "topic", "duration_minutes", "activity"]].rename(
                                columns={
                                    "subject": "Subject",
                                    "topic": "Focus Topic",
                                    "duration_minutes": "Duration (min)",
                                    "activity": "Activity",
                                }
                            )
                            st.dataframe(day_tbl, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: AI QUIZ GENERATOR
# ---------------------------------------------------------------------------
elif page == "📝 AI Quiz Generator":
    st.markdown(
        """
        <div class="hero-card">
            <h2>📝 AI Quiz Generator</h2>
            <p>Select any subject and topic to generate 4-option multiple-choice questions, grade instantly, and feed results into your AI analytics.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        qc1, qc2, qc3, qc4 = st.columns([1.2, 1.4, 0.8, 1.0])
        quiz_subj = qc1.selectbox("Select Subject", active_subjects, key="qz_subj")
        quiz_topic = qc2.selectbox("Select Topic", get_topics_for_subject(quiz_subj), key="qz_topic")
        num_qs = qc3.selectbox("Questions", options=[3, 4, 5], index=1, key="qz_num")
        use_llm_quiz = False
        with qc4:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            if st.button("🚀 Generate Quiz", type="primary", width="stretch"):
                quiz_obj = generate_quiz(
                    subject=quiz_subj,
                    topic=quiz_topic,
                    num_questions=int(num_qs),
                    use_external_llm=has_external_key,
                )
                st.session_state.active_quiz = quiz_obj
                st.session_state.quiz_eval = None
                st.session_state.quiz_saved = False
                st.session_state.quiz_instance_id = uuid.uuid4().hex[:8]
                st.rerun()

    active_quiz = st.session_state.get("active_quiz")
    if not active_quiz:
        st.info("Choose a subject and topic above, then click **Generate Quiz** to start an interactive practice quiz.")
    else:
        st.markdown(
            f"""
            <div class="info-card" style="padding:0.8rem 1.1rem;">
                <span class="badge badge-blue">{active_quiz['subject']}</span>
                <span class="badge badge-purple">{active_quiz['topic']}</span>
                <span class="badge badge-green">Generator: {active_quiz['generator_mode']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        questions = active_quiz["questions"]
        q_inst = st.session_state.get("quiz_instance_id", "default")

        if st.session_state.get("quiz_eval") is None:
            with st.form(f"quiz_attempt_form_{q_inst}"):
                user_answers = {}
                for idx, q in enumerate(questions):
                    st.markdown(f"**Q{idx + 1}. {q['question']}**")
                    user_answers[idx] = st.radio(
                        f"Select an option for Q{idx + 1}",
                        options=q["options"],
                        index=None,
                        key=f"q_ans_{q_inst}_{idx}",
                        label_visibility="collapsed",
                    )
                    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

                if st.form_submit_button("✅ Submit Quiz & Evaluate", type="primary"):
                    unanswered = [i + 1 for i, ans in user_answers.items() if ans is None]
                    if unanswered:
                        st.error(f"Please answer all questions before submitting (unanswered: Q{', Q'.join(map(str, unanswered))}).")
                    else:
                        eval_res = evaluate_quiz(questions, user_answers)
                        st.session_state.quiz_eval = eval_res
                        if not st.session_state.get("quiz_saved", False):
                            add_quiz_result(
                                subject=active_quiz["subject"],
                                topic=active_quiz["topic"],
                                score=eval_res["score"],
                                max_score=eval_res["max_score"],
                                quiz_date=date.today(),
                                source="AI Quiz",
                                duration_minutes=max(5, len(questions) * 3),
                            )
                            st.session_state.quiz_saved = True
                        st.rerun()
        else:
            res = st.session_state.quiz_eval
            pct = res["percentage"]
            if pct >= 80:
                st.success(f"🎉 Excellent work! You scored **{res['score']}/{res['max_score']} ({pct:.1f}%)**. Result saved to your learning profile!")
            elif pct >= 60:
                st.info(f"👍 Solid effort! You scored **{res['score']}/{res['max_score']} ({pct:.1f}%)**. Review the explanations below—result saved!")
            else:
                st.warning(f"📘 Keep practicing! You scored **{res['score']}/{res['max_score']} ({pct:.1f}%)**. This topic has been flagged for extra revision.")

            for item in res["breakdown"]:
                icon = "✅" if item["is_correct"] else "❌"
                border_col = "#10B981" if item["is_correct"] else "#EF4444"
                st.markdown(
                    f"""
                    <div class="info-card" style="border-left:5px solid {border_col};">
                        <div style="font-weight:700;color:#0F172A;">{icon} Q{item['number']}: {item['question']}</div>
                        <div style="font-size:0.9rem;margin-top:0.35rem;">
                            <b>Your Answer:</b> {item['selected']} &nbsp;|&nbsp;
                            <b>Correct Answer:</b> <span style="color:#065F46;font-weight:600;">{item['correct_answer']}</span>
                        </div>
                        <div style="font-size:0.86rem;color:#475569;margin-top:0.3rem;">
                            <b>Explanation:</b> {item['explanation']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if st.button("🔄 Generate Another Quiz on This Topic", type="primary"):
                quiz_obj = generate_quiz(
                    subject=active_quiz["subject"],
                    topic=active_quiz["topic"],
                    num_questions=len(questions),
                    use_external_llm=has_external_key,
                )
                st.session_state.active_quiz = quiz_obj
                st.session_state.quiz_eval = None
                st.session_state.quiz_saved = False
                st.session_state.quiz_instance_id = uuid.uuid4().hex[:8]
                st.rerun()


# ---------------------------------------------------------------------------
# PAGE 6: PROGRESS TRACKING
# ---------------------------------------------------------------------------
elif page == "📈 Progress Tracking":
    st.markdown(
        """
        <div class="hero-card">
            <h2>📈 Progress Tracking</h2>
            <p>Track weekly & monthly performance charts, compare earlier vs. recent scores, and monitor completed study sessions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fb = generate_progress_feedback(summary, subject_df)
    if fb["tone"] == "success":
        st.success(f"**{fb['headline']}** — {fb['message']}")
    elif fb["tone"] == "warning":
        st.warning(f"**{fb['headline']}** — {fb['message']}")
    else:
        st.info(f"**{fb['headline']}** — {fb['message']}")

    f_col1, f_col2 = st.columns(2)
    period_choice = f_col1.radio(
        "Time Window",
        ["Weekly (Last 7 Days)", "Monthly (Last 30 Days)", "All Time"],
        horizontal=True,
    )
    subj_filter = f_col2.selectbox("Filter Subject", ["All Subjects"] + active_subjects)
    window_days = 7 if period_choice.startswith("Weekly") else (30 if period_choice.startswith("Monthly") else None)

    c_p1, c_p2 = st.columns(2)
    with c_p1:
        st.plotly_chart(
            quiz_trend_chart(quiz_df, window_days=window_days, subject_filter=subj_filter),
            width="stretch",
        )
    with c_p2:
        st.plotly_chart(previous_vs_recent_chart(quiz_df), width="stretch")

    c_s1, c_s2 = st.columns([1.25, 1.0])
    with c_s1:
        study_days = 7 if period_choice.startswith("Weekly") else 30
        st.plotly_chart(study_hours_chart(sessions_df, days=study_days), width="stretch")
    with c_s2:
        st.subheader("📝 Log Completed Study Session")
        with st.form("progress_study_log"):
            ls_subj = st.selectbox("Subject", active_subjects)
            ls_topic = st.selectbox("Topic", get_topics_for_subject(ls_subj))
            ls_mins = st.number_input("Duration (minutes)", min_value=10, max_value=240, value=45, step=5)
            ls_act = st.selectbox("Activity Type", ["Concept Review", "Practice Problems", "Active Recall", "Mock Test"])
            ls_date = st.date_input("Date", value=date.today(), max_value=date.today())
            if st.form_submit_button("Save Study Session", type="primary", width="stretch"):
                add_study_session(ls_subj, ls_topic, int(ls_mins), ls_act, ls_date, True)
                st.success(f"Logged {int(ls_mins)} minutes of {ls_subj}!")
                st.rerun()

    st.subheader("✅ Completed Study Sessions History")
    if sessions_df.empty:
        st.info("No completed study sessions recorded yet.")
    else:
        done_df = sessions_df[sessions_df["completed"]].sort_values("date_dt", ascending=False)
        st.dataframe(
            done_df[["date", "subject", "topic", "duration_minutes", "activity_type"]].rename(
                columns={
                    "date": "Date",
                    "subject": "Subject",
                    "topic": "Topic",
                    "duration_minutes": "Minutes",
                    "activity_type": "Activity",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ---------------------------------------------------------------------------
# PAGE 7: STUDENT PROFILE
# ---------------------------------------------------------------------------
elif page == "👤 Student Profile":
    st.markdown(
        """
        <div class="hero-card">
            <h2>👤 Student Profile</h2>
            <p>Manage your personal learning details, active subjects, and academic goals. All changes persist automatically across sessions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    known_subject_options = list(dict.fromkeys(list(SUBJECT_TOPICS.keys()) + profile.get("subjects", [])))

    with st.form("student_profile_form"):
        p1, p2 = st.columns(2)
        p_name = p1.text_input("Student Name", value=profile.get("name", ""))
        p_class = p2.text_input("Class / Grade", value=profile.get("grade_class", ""))

        p_subjects = st.multiselect(
            "Enrolled Subjects",
            options=known_subject_options,
            default=[s for s in profile.get("subjects", DEFAULT_SUBJECTS) if s in known_subject_options],
        )
        extra_subject = st.text_input("Add an Optional Custom Subject (optional)", placeholder="e.g., Computer Science")

        p3, p4 = st.columns(2)
        p_daily_hrs = p3.number_input(
            "Daily Study Goal (Hours)",
            min_value=0.5,
            max_value=14.0,
            value=float(profile.get("daily_goal_hours", 3.5)),
            step=0.5,
        )
        p_target = p4.number_input(
            "Target Overall Score (%)",
            min_value=30.0,
            max_value=100.0,
            value=float(profile.get("target_score", 85.0)),
            step=1.0,
        )

        p_goals = st.text_area(
            "Academic Goals",
            value=profile.get("academic_goals", ""),
            height=100,
        )

        if st.form_submit_button("💾 Save Profile Changes", type="primary"):
            updated_subjects = list(p_subjects)
            if extra_subject and extra_subject.strip() and extra_subject.strip() not in updated_subjects:
                updated_subjects.append(extra_subject.strip())

            ok, err = validate_profile(p_name, p_class, updated_subjects, p_goals, p_daily_hrs, p_target)
            if not ok:
                st.error(err)
            else:
                new_profile = {
                    "name": p_name.strip(),
                    "grade_class": p_class.strip(),
                    "subjects": updated_subjects,
                    "academic_goals": p_goals.strip(),
                    "daily_goal_hours": float(p_daily_hrs),
                    "target_score": float(p_target),
                }
                save_profile(new_profile)
                st.success("Profile updated and saved locally! Your settings will persist even after closing the app.")
                st.rerun()

    st.caption(f"Last updated: {profile.get('updated_at', 'N/A')} · Stored locally in `data/student_profile.json`")
