# SmartStudy AI – Your Personal AI Learning Assistant

SmartStudy AI is a full-featured **AI Personalized Study Assistant** web application built for a school-level AI Capstone Project. It analyzes student quiz performance, identifies weak subjects and topics using machine learning and statistical trend modeling, recommends study priorities with transparent explanations, generates adaptive daily/weekly timetables, and provides an interactive topic-based MCQ quiz engine.

---

## Key Features

1. **Interactive Dashboard**
   - Displays student name, class, academic goals, total study hours, quiz average, learning progress toward target score, and study streak.
   - Includes a live **Daily Study Progress Tracker**, quick study-time logger, subject-wise bar & radar charts, and an **AI Next Best Action** card.
2. **Student Performance Analysis**
   - Submit quiz or exam marks for **Physics, Chemistry, Biology, Mathematics, English** (plus custom subjects/topics) with full input validation.
   - Automatically classifies subjects into **Strong (≥80%)**, **Developing (65–79%)**, and **Needs Attention (<65%)**.
   - Flags topics needing revision and visualizes quiz performance trends.
3. **AI Personalized Study Recommendations (Transparent Hybrid Architecture)**
   - **Scikit-learn `LinearRegression`**: Fits chronological score trajectories per subject to estimate improvement velocity (`pts/quiz`) and forecast the next quiz score.
   - **Scikit-learn `StandardScaler` + `KMeans`**: Groups assessed subjects into mastery clusters (*High Mastery*, *Developing*, *Priority Focus*).
   - **Rule-Based Pedagogical Layer**: Translates ML priority scores, weak topics, and spaced-repetition intervals into actionable strategies with clear *"Why this recommendation?"* explanations.
   - **Optional External LLM Coach**: If `OPENAI_API_KEY` or `GEMINI_API_KEY` is configured in `.env`, enriches top tips/quizzes; otherwise runs **100% offline** with zero paid API dependency.
4. **Smart Study Planner**
   - Generates personalized **Daily** (with exact time slots and restorative short breaks) and **7-Day Weekly** timetables based on available daily study hours.
   - Allocates proportionally more study blocks to weaker, higher-priority subjects.
   - Checking off tasks automatically logs completed study sessions and updates Dashboard & Progress Tracking metrics.
5. **AI Quiz Generator**
   - Covers all 5 core subjects and 25 curriculum topics with 4-option MCQs, parameterized numerical problem synthesis (Math & Physics), and optional LLM generation.
   - Grades answers automatically, displays detailed explanations, and saves scores into `data/quiz_results.csv`.
6. **Progress Tracking & Persistent Student Profile**
   - Weekly, monthly, and all-time performance charts, earlier vs. recent score comparisons, completed study hour logs, and data-grounded encouragement feedback.
   - Student profile (`data/student_profile.json`) persists across app restarts.

---

## Project Structure

```text
smartstudy_ai/
├── app.py                  # Main Streamlit web application & page routing
├── config.py               # Curriculum subjects/topics, thresholds, colors, env vars
├── data_manager.py         # Local JSON/CSV persistence, input validation, sample data seeding
├── ml_analyzer.py          # Pandas/NumPy/Scikit-learn trend regression & KMeans clustering
├── recommender.py          # Hybrid ML + rule-based (+ optional LLM) study recommendations
├── study_planner.py        # Priority-weighted daily & weekly timetable generator
├── quiz_engine.py          # Curated + parametric MCQ generator and auto-evaluator
├── ui_components.py        # Custom CSS light theme (blue/purple/white) & Plotly charts
├── requirements.txt        # Python dependencies
├── .env.example            # Optional API key template
├── .streamlit/
│   └── config.toml         # Streamlit light theme configuration
├── data/                   # Auto-created local JSON/CSV student data files
└── tests/
    └── test_core.py        # Automated pytest suite for core modules & UI smoke tests
```

---

## Installation & Running Locally

### 1. Prerequisites
- Python 3.10+ installed on your machine.

### 2. Create & Activate Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
cd smartstudy_ai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd smartstudy_ai
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Configure External AI API Keys
SmartStudy AI works completely offline out of the box. If you optionally want LLM-enhanced tips or extra quiz generation:
1. Copy `.env.example` to `.env`
2. Add either `OPENAI_API_KEY=...` or `GEMINI_API_KEY=...`

### 5. Launch the Application
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501` pre-loaded with realistic demonstration data for a Grade 11 student across 5 subjects and 20 quiz records.

---

## Running Automated Tests
```bash
pytest -v
```
