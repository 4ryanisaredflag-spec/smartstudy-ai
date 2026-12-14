"""Machine learning and statistical performance analytics using Pandas, NumPy, and Scikit-learn."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import MODERATE_THRESHOLD, STRONG_THRESHOLD, SUBJECT_TOPICS

# Try importing Scikit-learn; fall back to mathematically equivalent NumPy OLS & Lloyd's K-Means
# if an OS Application Control policy blocks sklearn C-extension DLLs at runtime.
try:
    from sklearn.cluster import KMeans as _SklearnKMeans
    from sklearn.linear_model import LinearRegression as _SklearnLinearRegression
    from sklearn.preprocessing import StandardScaler as _SklearnStandardScaler

    ML_BACKEND = "Scikit-learn (LinearRegression & KMeans)"
    _HAS_SKLEARN = True
except (ImportError, OSError):
    _SklearnKMeans = None
    _SklearnLinearRegression = None
    _SklearnStandardScaler = None
    ML_BACKEND = "NumPy ML Engine (OLS LinearRegression & Lloyd's K-Means fallback)"
    _HAS_SKLEARN = False


def get_ml_backend_name() -> str:
    """Return the active ML computation backend honestly."""
    return ML_BACKEND


def classify_strength(avg_score: Optional[float]) -> str:
    """Classify subject performance into clear academic strength tiers."""
    if avg_score is None or np.isnan(avg_score):
        return "Not Assessed"
    if avg_score >= STRONG_THRESHOLD:
        return "Strong"
    if avg_score >= MODERATE_THRESHOLD:
        return "Moderate"
    return "Needs Attention"


def _fit_score_trend(percentages: np.ndarray) -> Tuple[float, float, Optional[float]]:
    """Fit Linear Regression on chronological quiz attempts.

    Uses Scikit-learn LinearRegression when available, or closed-form NumPy OLS otherwise.

    Returns:
        (slope_per_quiz, predicted_next_score, r2_score_or_none)
    """
    n = len(percentages)
    if n == 0:
        return 0.0, 0.0, None
    if n == 1:
        return 0.0, float(percentages[0]), None

    x = np.arange(n, dtype=float)
    y = percentages.astype(float)

    if _HAS_SKLEARN and _SklearnLinearRegression is not None:
        X = x.reshape(-1, 1)
        model = _SklearnLinearRegression()
        model.fit(X, y)
        slope = float(model.coef_[0])
        next_pred = float(np.clip(model.predict(np.array([[float(n)]]))[0], 0.0, 100.0))
        r2 = float(model.score(X, y)) if np.std(y) > 1e-9 else 1.0
    else:
        # Exact Ordinary Least Squares regression
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        denom = float(np.sum((x - x_mean) ** 2))
        slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom) if denom > 0 else 0.0
        intercept = y_mean - slope * x_mean
        y_hat = slope * x + intercept
        next_pred = float(np.clip(slope * float(n) + intercept, 0.0, 100.0))
        ss_tot = float(np.sum((y - y_mean) ** 2))
        ss_res = float(np.sum((y - y_hat) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-9 else 1.0

    return round(slope, 2), round(next_pred, 1), round(r2, 2)


def _kmeans_cluster_features(features: pd.DataFrame, n_clusters: int) -> np.ndarray:
    """Standardize features and run K-Means clustering (Scikit-learn or NumPy Lloyd's algorithm)."""
    X = features.to_numpy(dtype=float)
    if _HAS_SKLEARN and _SklearnStandardScaler is not None and _SklearnKMeans is not None:
        scaler = _SklearnStandardScaler()
        X_scaled = scaler.fit_transform(X)
        kmeans = _SklearnKMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        return kmeans.fit_predict(X_scaled)

    # Pure NumPy Z-score standardization + deterministic K-Means++ / Lloyd's iteration
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)
    stds = np.where(stds < 1e-9, 1.0, stds)
    X_scaled = (X - means) / stds

    rng = np.random.default_rng(42)
    # Initialize centroids spread across sorted first feature (avg_score)
    order = np.argsort(X_scaled[:, 0])
    init_indices = order[np.linspace(0, len(order) - 1, n_clusters, dtype=int)]
    centroids = X_scaled[init_indices].copy()

    labels = np.zeros(len(X_scaled), dtype=int)
    for _ in range(50):
        dists = np.linalg.norm(X_scaled[:, None, :] - centroids[None, :, :], axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for k in range(n_clusters):
            members = X_scaled[labels == k]
            if len(members) > 0:
                centroids[k] = np.mean(members, axis=0)
            else:
                centroids[k] = X_scaled[rng.integers(0, len(X_scaled))]
    return labels


def compute_subject_metrics(
    quiz_df: pd.DataFrame,
    active_subjects: List[str],
    sessions_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute per-subject statistics, LinearRegression trends, and KMeans mastery clusters."""
    today = date.today()
    extra_subjects = quiz_df["subject"].unique().tolist() if not quiz_df.empty else []
    subjects = list(dict.fromkeys(list(active_subjects) + extra_subjects))

    rows: List[Dict[str, Any]] = []
    for subj in subjects:
        sub_q = quiz_df[quiz_df["subject"] == subj].sort_values("date_dt") if not quiz_df.empty else pd.DataFrame()
        study_mins = 0
        if sessions_df is not None and not sessions_df.empty:
            sub_s = sessions_df[(sessions_df["subject"] == subj) & (sessions_df["completed"])]
            study_mins = int(sub_s["duration_minutes"].sum()) if not sub_s.empty else 0

        if sub_q.empty:
            rows.append(
                {
                    "subject": subj,
                    "quiz_count": 0,
                    "avg_score": np.nan,
                    "latest_score": np.nan,
                    "best_score": np.nan,
                    "lowest_score": np.nan,
                    "std_dev": 0.0,
                    "trend_slope": 0.0,
                    "predicted_next": np.nan,
                    "trend_r2": None,
                    "days_since_last": 30,
                    "study_hours": round(study_mins / 60.0, 2),
                    "strength_tier": "Not Assessed",
                    "priority_score": 55.0,
                    "ml_cluster": "Needs Baseline",
                }
            )
            continue

        pcts = sub_q["percentage"].to_numpy(dtype=float)
        avg_score = round(float(np.mean(pcts)), 1)
        latest_score = round(float(pcts[-1]), 1)
        best_score = round(float(np.max(pcts)), 1)
        lowest_score = round(float(np.min(pcts)), 1)
        std_dev = round(float(np.std(pcts)), 1)
        slope, pred_next, r2 = _fit_score_trend(pcts)

        last_dt = sub_q["date_dt"].max().date()
        days_since = max(0, (today - last_dt).days)

        # Composite urgency score (0-100): combines score gap below 85%, downward trend, and recency gap
        score_deficit = max(0.0, 85.0 - avg_score) * 1.45
        trend_penalty = max(0.0, -slope * 2.5)
        recency_penalty = min(15.0, days_since * 0.9)
        study_relief = min(10.0, (study_mins / 60.0) * 1.5)
        priority = float(np.clip(score_deficit + trend_penalty + recency_penalty - study_relief + 15.0, 5.0, 100.0))

        rows.append(
            {
                "subject": subj,
                "quiz_count": int(len(sub_q)),
                "avg_score": avg_score,
                "latest_score": latest_score,
                "best_score": best_score,
                "lowest_score": lowest_score,
                "std_dev": std_dev,
                "trend_slope": slope,
                "predicted_next": pred_next,
                "trend_r2": r2,
                "days_since_last": int(days_since),
                "study_hours": round(study_mins / 60.0, 2),
                "strength_tier": classify_strength(avg_score),
                "priority_score": round(priority, 1),
                "ml_cluster": "Unclustered",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    assessed_mask = df["quiz_count"] > 0
    assessed = df[assessed_mask].copy()
    if len(assessed) >= 3:
        features = assessed[["avg_score", "trend_slope", "days_since_last"]].copy()
        features["days_since_last"] = -features["days_since_last"]
        n_clusters = min(3, len(assessed))
        labels = _kmeans_cluster_features(features, n_clusters)
        assessed["_cluster_id"] = labels

        cluster_means = assessed.groupby("_cluster_id")["avg_score"].mean().sort_values(ascending=False)
        tier_names = ["High Mastery", "Developing", "Priority Focus"]
        cluster_map = {
            cid: tier_names[min(idx, len(tier_names) - 1)]
            for idx, cid in enumerate(cluster_means.index)
        }
        df.loc[assessed_mask, "ml_cluster"] = assessed["_cluster_id"].map(cluster_map).values
    elif len(assessed) > 0:
        df.loc[assessed_mask, "ml_cluster"] = df.loc[assessed_mask, "avg_score"].apply(
            lambda s: "High Mastery" if s >= STRONG_THRESHOLD else ("Developing" if s >= MODERATE_THRESHOLD else "Priority Focus")
        )

    return df.sort_values("priority_score", ascending=False).reset_index(drop=True)


def compute_topic_metrics(quiz_df: pd.DataFrame, active_subjects: List[str]) -> pd.DataFrame:
    """Analyze topic-level mastery and identify topics requiring revision."""
    rows: List[Dict[str, Any]] = []

    seen_pairs = set()
    if not quiz_df.empty:
        grouped = quiz_df.sort_values("date_dt").groupby(["subject", "topic"], as_index=False)
        for _, grp in grouped:
            subj = grp["subject"].iloc[0]
            topic = grp["topic"].iloc[0]
            seen_pairs.add((subj, topic))
            pcts = grp["percentage"].to_numpy(dtype=float)
            avg_pct = round(float(np.mean(pcts)), 1)
            latest_pct = round(float(pcts[-1]), 1)
            slope, _, _ = _fit_score_trend(pcts)
            needs_rev = avg_pct < 70.0 or latest_pct < 70.0
            rows.append(
                {
                    "subject": subj,
                    "topic": topic,
                    "attempts": int(len(grp)),
                    "avg_score": avg_pct,
                    "latest_score": latest_pct,
                    "trend_slope": slope,
                    "status": "Needs Revision" if needs_rev else ("Mastered" if avg_pct >= 80.0 else "On Track"),
                    "needs_revision": bool(needs_rev),
                    "last_practiced": grp["date_dt"].max().strftime("%Y-%m-%d"),
                }
            )

    for subj in active_subjects:
        for topic in SUBJECT_TOPICS.get(subj, []):
            if (subj, topic) not in seen_pairs:
                rows.append(
                    {
                        "subject": subj,
                        "topic": topic,
                        "attempts": 0,
                        "avg_score": np.nan,
                        "latest_score": np.nan,
                        "trend_slope": 0.0,
                        "status": "Not Tested Yet",
                        "needs_revision": True,
                        "last_practiced": "Never",
                    }
                )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(
        by=["needs_revision", "avg_score"],
        ascending=[False, True],
        na_position="last",
    ).reset_index(drop=True)


def compute_overall_summary(
    quiz_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    profile: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute top-level KPIs, study streak, daily tracker, and improvement delta."""
    today = date.today()
    daily_goal_hours = float(profile.get("daily_goal_hours", 3.5))
    target_score = float(profile.get("target_score", 85.0))

    if quiz_df.empty:
        overall_avg = 0.0
        recent_avg = 0.0
        previous_avg = 0.0
        improvement_delta = 0.0
        overall_slope = 0.0
        total_quizzes = 0
    else:
        pcts = quiz_df["percentage"].to_numpy(dtype=float)
        overall_avg = round(float(np.mean(pcts)), 1)
        total_quizzes = int(len(quiz_df))
        overall_slope, _, _ = _fit_score_trend(pcts)

        split_idx = max(1, len(pcts) // 2)
        if len(pcts) >= 4:
            recent_n = min(5, len(pcts) // 2)
            previous_avg = round(float(np.mean(pcts[:-recent_n])), 1)
            recent_avg = round(float(np.mean(pcts[-recent_n:])), 1)
        elif len(pcts) >= 2:
            previous_avg = round(float(np.mean(pcts[:split_idx])), 1)
            recent_avg = round(float(np.mean(pcts[split_idx:])), 1)
        else:
            previous_avg = overall_avg
            recent_avg = overall_avg
        improvement_delta = round(recent_avg - previous_avg, 1)

    if sessions_df.empty:
        total_hours = 0.0
        today_hours = 0.0
        weekly_hours = 0.0
        completed_sessions = 0
        streak_days = 0
    else:
        done = sessions_df[sessions_df["completed"]].copy()
        total_hours = round(float(done["duration_minutes"].sum()) / 60.0, 1)
        completed_sessions = int(len(done))

        today_mask = done["date_dt"].dt.date == today
        today_hours = round(float(done.loc[today_mask, "duration_minutes"].sum()) / 60.0, 2)

        week_ago = today - pd.Timedelta(days=6)
        week_mask = done["date_dt"].dt.date >= week_ago
        weekly_hours = round(float(done.loc[week_mask, "duration_minutes"].sum()) / 60.0, 1)

        active_dates = set(done["date_dt"].dt.date.tolist())
        if not quiz_df.empty:
            active_dates.update(quiz_df["date_dt"].dt.date.tolist())
        streak_days = 0
        cursor = today
        if cursor not in active_dates and (cursor - pd.Timedelta(days=1)) in active_dates:
            cursor = cursor - pd.Timedelta(days=1)
        while cursor in active_dates:
            streak_days += 1
            cursor -= pd.Timedelta(days=1)

    daily_goal_pct = min(100.0, round((today_hours / max(0.5, daily_goal_hours)) * 100.0, 1))
    learning_progress_pct = min(100.0, round((overall_avg / max(1.0, target_score)) * 100.0, 1)) if overall_avg > 0 else 0.0

    return {
        "overall_avg": overall_avg,
        "recent_avg": recent_avg,
        "previous_avg": previous_avg,
        "improvement_delta": improvement_delta,
        "overall_slope": overall_slope,
        "total_quizzes": total_quizzes,
        "total_study_hours": total_hours,
        "today_study_hours": today_hours,
        "weekly_study_hours": weekly_hours,
        "daily_goal_hours": daily_goal_hours,
        "daily_goal_pct": daily_goal_pct,
        "completed_sessions": completed_sessions,
        "streak_days": streak_days,
        "target_score": target_score,
        "learning_progress_pct": learning_progress_pct,
    }
