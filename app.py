"""
Diabetes Predictor - Upgraded Streamlit App

Features
--------
- 3 selectable ML models: Logistic Regression, Random Forest and SVM
- Patient record storage (SQLite locally, optional Supabase cloud database)
- Search, download and delete saved patient records
- Attractive downloadable PDF patient report
- Model comparison and feature-importance charts

Run locally:
    streamlit run app.py

Deploy:
    Push this folder to GitHub and deploy app.py on Streamlit Community Cloud.
    For permanent cloud storage, add SUPABASE_URL and SUPABASE_KEY in
    Streamlit Secrets. See README.md for the complete setup.
"""

from __future__ import annotations

import io
import os
import sqlite3
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import requests
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


# ----------------------------------------------------------------------------
# Project information
# ----------------------------------------------------------------------------

APP_TITLE = "Diabetes Predictor"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(BASE_DIR, "diabetes.csv")
LOCAL_DB_FILE = os.path.join(BASE_DIR, "patient_records.db")
SUPABASE_TABLE = "patient_records"

TEAM_MEMBERS = [
    ("Amarjeet Thakur", "24SCSE1430117"),
    ("Vaibhav Singh", "24SCSE1430093"),
    ("Mohd Shayan", "24SCSE1430273"),
]
PROJECT_GUIDE = "Priyanshu Dwivedi"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# These medical values cannot really be zero. In this dataset, zero means
# that the value was missing, so the model pipeline replaces it with median.
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

RECORD_COLUMNS = [
    "id",
    "created_at",
    "patient_name",
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree_function",
    "age",
    "model_name",
    "diabetes_probability",
    "risk_level",
    "result",
]


# ----------------------------------------------------------------------------
# Storage: Supabase cloud database (permanent) or SQLite (local)
# ----------------------------------------------------------------------------

def get_secret(name: str) -> str | None:
    """Read a Streamlit secret safely, even when no secrets file exists."""
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    if value:
        return str(value).strip()
    return os.getenv(name)


def supabase_config() -> tuple[str, str] | None:
    url = get_secret("SUPABASE_URL")
    key = get_secret("SUPABASE_KEY")
    if url and key:
        return url.rstrip("/"), key
    return None


def supabase_headers(key: str, prefer: str | None = None) -> dict[str, str]:
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    if prefer:
        headers["Prefer"] = prefer
    return headers


def init_local_db() -> None:
    """Create the local SQLite table if it does not already exist."""
    with sqlite3.connect(LOCAL_DB_FILE) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patient_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                pregnancies INTEGER,
                glucose REAL,
                blood_pressure REAL,
                skin_thickness REAL,
                insulin REAL,
                bmi REAL,
                diabetes_pedigree_function REAL,
                age INTEGER,
                model_name TEXT,
                diabetes_probability REAL,
                risk_level TEXT,
                result TEXT
            )
            """
        )
        conn.commit()


def empty_records_df() -> pd.DataFrame:
    return pd.DataFrame(columns=RECORD_COLUMNS)


def normalise_records(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return empty_records_df()
    df = pd.DataFrame(rows)
    for column in RECORD_COLUMNS:
        if column not in df.columns:
            df[column] = None
    return df[RECORD_COLUMNS].sort_values("id", ascending=False).reset_index(drop=True)


def save_record_local(record: dict[str, Any]) -> dict[str, Any]:
    init_local_db()
    columns = [column for column in RECORD_COLUMNS if column != "id"]
    placeholders = ", ".join(["?"] * len(columns))
    values = [record.get(column) for column in columns]

    with sqlite3.connect(LOCAL_DB_FILE) as conn:
        cursor = conn.execute(
            f"INSERT INTO patient_records ({', '.join(columns)}) VALUES ({placeholders})",
            values,
        )
        conn.commit()
        record_id = cursor.lastrowid

    saved = dict(record)
    saved["id"] = record_id
    return saved


def save_record(record: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
    """
    Save a record.

    Returns: (saved_record, storage_label, warning)
    If Supabase is configured, data stays in the cloud database even if the
    Streamlit app or GitHub repository is removed. If cloud saving fails,
    the record is saved locally and a warning is returned.
    """
    config = supabase_config()
    if config:
        url, key = config
        payload = {column: record.get(column) for column in RECORD_COLUMNS if column not in {"id", "created_at"}}
        try:
            response = requests.post(
                f"{url}/rest/v1/{SUPABASE_TABLE}",
                headers=supabase_headers(key, prefer="return=representation"),
                json=payload,
                timeout=20,
            )
            response.raise_for_status()
            rows = response.json()
            saved = rows[0] if rows else dict(record)
            return saved, "Supabase cloud database", None
        except Exception as exc:
            saved = save_record_local(record)
            return saved, "Local SQLite database", f"Cloud save failed, so the record was saved locally. Error: {exc}"

    saved = save_record_local(record)
    return saved, "Local SQLite database", None


def load_records() -> tuple[pd.DataFrame, str, str | None]:
    """Load records from Supabase if configured, otherwise from SQLite."""
    config = supabase_config()
    if config:
        url, key = config
        try:
            response = requests.get(
                f"{url}/rest/v1/{SUPABASE_TABLE}",
                headers=supabase_headers(key),
                params={"select": "*", "order": "id.desc"},
                timeout=20,
            )
            response.raise_for_status()
            return normalise_records(response.json()), "Supabase cloud database", None
        except Exception as exc:
            warning = f"Could not load cloud records. Showing local records instead. Error: {exc}"
            df, label, _ = load_records_local()
            return df, label, warning

    return load_records_local()


def load_records_local() -> tuple[pd.DataFrame, str, str | None]:
    init_local_db()
    with sqlite3.connect(LOCAL_DB_FILE) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM patient_records ORDER BY id DESC").fetchall()
    return normalise_records([dict(row) for row in rows]), "Local SQLite database", None


def delete_records(record_ids: list[int]) -> tuple[str, str | None]:
    """Delete selected records by ID."""
    if not record_ids:
        return "No records selected", None

    config = supabase_config()
    if config:
        url, key = config
        id_filter = "in.(" + ",".join(str(int(record_id)) for record_id in record_ids) + ")"
        try:
            response = requests.delete(
                f"{url}/rest/v1/{SUPABASE_TABLE}",
                headers=supabase_headers(key, prefer="return=minimal"),
                params={"id": id_filter},
                timeout=20,
            )
            response.raise_for_status()
            return "Supabase cloud database", None
        except Exception as exc:
            return "Supabase cloud database", f"Cloud delete failed. Error: {exc}"

    init_local_db()
    placeholders = ", ".join(["?"] * len(record_ids))
    with sqlite3.connect(LOCAL_DB_FILE) as conn:
        conn.execute(f"DELETE FROM patient_records WHERE id IN ({placeholders})", record_ids)
        conn.commit()
    return "Local SQLite database", None


def delete_all_records() -> tuple[str, str | None]:
    """Delete every saved record from the active storage."""
    config = supabase_config()
    if config:
        url, key = config
        try:
            response = requests.delete(
                f"{url}/rest/v1/{SUPABASE_TABLE}",
                headers=supabase_headers(key, prefer="return=minimal"),
                params={"id": "gt.0"},
                timeout=20,
            )
            response.raise_for_status()
            return "Supabase cloud database", None
        except Exception as exc:
            return "Supabase cloud database", f"Cloud delete failed. Error: {exc}"

    init_local_db()
    with sqlite3.connect(LOCAL_DB_FILE) as conn:
        conn.execute("DELETE FROM patient_records")
        conn.commit()
    return "Local SQLite database", None


# ----------------------------------------------------------------------------
# Machine-learning models
# ----------------------------------------------------------------------------

@st.cache_resource(show_spinner="Training Logistic Regression, Random Forest and SVM models...")
def train_models():
    """Train and compare the three models used by the app."""
    df = pd.read_csv(DATASET_FILE)

    # Match the project notebook method: replace missing zero values with the
    # dataset median before splitting, then scale features for all models.
    for column in ZERO_AS_MISSING:
        df[column] = df[column].replace(0, np.nan)
        df[column] = df[column].fillna(df[column].median())

    X = df[FEATURES]
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=100,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SVC(probability=True, kernel="rbf", random_state=42)),
            ]
        ),
    }

    metric_rows = []
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]
        metric_rows.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(y_test, predictions, zero_division=0),
                "Recall": recall_score(y_test, predictions, zero_division=0),
                "F1-Score": f1_score(y_test, predictions, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, probabilities),
            }
        )

    metrics = pd.DataFrame(metric_rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)

    random_forest = models["Random Forest"].named_steps["model"]
    feature_importance = pd.Series(random_forest.feature_importances_, index=FEATURES).sort_values(ascending=False)

    return models, metrics, feature_importance


def risk_level(probability: float) -> str:
    if probability >= 0.65:
        return "HIGH"
    if probability >= 0.40:
        return "MEDIUM"
    return "LOW"


def result_text(probability: float) -> str:
    return "LIKELY DIABETIC" if probability >= 0.50 else "LIKELY NOT DIABETIC"


def suggestion_for(probability: float) -> str:
    if probability >= 0.65:
        return (
            "The predicted risk is high. Please consult a doctor for proper medical tests. "
            "Control sugar intake, stay physically active and monitor weight and glucose regularly."
        )
    if probability >= 0.40:
        return (
            "The predicted risk is medium. A medical check-up is recommended. "
            "Maintain a balanced diet, exercise regularly and monitor glucose."
        )
    return (
        "The predicted risk is low. Maintain a healthy lifestyle with a balanced diet, "
        "regular exercise and periodic health check-ups."
    )


def predict_with_all_models(models: dict[str, Pipeline], input_df: pd.DataFrame) -> list[dict[str, Any]]:
    predictions = []
    for model_name, model in models.items():
        probability = float(model.predict_proba(input_df)[0][1])
        predictions.append(
            {
                "Model": model_name,
                "Diabetes Probability": probability,
                "Risk Level": risk_level(probability),
                "Result": result_text(probability),
            }
        )
    return predictions


# ----------------------------------------------------------------------------
# Attractive PDF report
# ----------------------------------------------------------------------------

def generate_pdf_report(record: dict[str, Any], model_accuracy: float | None = None) -> bytes:
    """Create a polished one-page PDF report for one patient record."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title=f"Diabetes Report - {record.get('patient_name', 'Patient')}",
        author="Diabetes Predictor Project Team",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.white,
        alignment=TA_CENTER,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=14,
        textColor=colors.HexColor("#D9F3EE"),
        alignment=TA_CENTER,
    )
    heading_style = ParagraphStyle(
        "ReportHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=17,
        textColor=colors.HexColor("#12355B"),
        spaceBefore=8,
        spaceAfter=6,
    )
    normal_style = ParagraphStyle(
        "ReportNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#263238"),
    )
    small_style = ParagraphStyle(
        "ReportSmall",
        parent=normal_style,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#607D8B"),
        alignment=TA_CENTER,
    )

    probability = float(record.get("diabetes_probability") or 0)
    result = str(record.get("result") or result_text(probability))
    risk = str(record.get("risk_level") or risk_level(probability))
    result_color = colors.HexColor("#B3261E") if result == "LIKELY DIABETIC" else colors.HexColor("#137333")
    if risk == "MEDIUM" and result != "LIKELY DIABETIC":
        result_color = colors.HexColor("#B06000")

    story = []

    header = Table(
        [
            [Paragraph("DIABETES PREDICTOR", title_style)],
            [Paragraph("Machine Learning Based Patient Risk Report", subtitle_style)],
        ],
        colWidths=[178 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#12355B")),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 12),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
            ]
        )
    )
    story.append(header)
    story.append(Spacer(1, 6 * mm))

    summary_data = [
        ["Patient Name", str(record.get("patient_name") or "Patient")],
        ["Report Date", str(record.get("created_at") or datetime.now().strftime("%d-%m-%Y %H:%M"))],
        ["Model Used", str(record.get("model_name") or "-")],
    ]
    if model_accuracy is not None:
        summary_data.append(["Model Test Accuracy", f"{model_accuracy * 100:.1f}%"])

    summary_table = Table(summary_data, colWidths=[55 * mm, 123 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#E3F2F1")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#12355B")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0BEC5")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 5 * mm))

    result_table = Table(
        [
            [Paragraph(f"<b>{escape(result)}</b>", ParagraphStyle("Result", parent=normal_style, fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=colors.white, alignment=TA_CENTER))],
            [Paragraph(f"Diabetes Probability: <b>{probability * 100:.1f}%</b> &nbsp;&nbsp;|&nbsp;&nbsp; Risk Level: <b>{escape(risk)}</b>", ParagraphStyle("ResultSub", parent=normal_style, fontSize=11, leading=14, textColor=colors.white, alignment=TA_CENTER))],
        ],
        colWidths=[178 * mm],
    )
    result_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), result_color),
                ("TOPPADDING", (0, 0), (-1, 0), 10),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 10),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
            ]
        )
    )
    story.append(result_table)

    story.append(Paragraph("Patient Medical Details", heading_style))
    detail_rows = [
        ["Medical Detail", "Value"],
        ["Pregnancies", record.get("pregnancies")],
        ["Glucose (mg/dL)", record.get("glucose")],
        ["Blood Pressure (mmHg)", record.get("blood_pressure")],
        ["Skin Thickness (mm)", record.get("skin_thickness")],
        ["Insulin (µU/mL)", record.get("insulin")],
        ["BMI", record.get("bmi")],
        ["Diabetes Pedigree Function", record.get("diabetes_pedigree_function")],
        ["Age (years)", record.get("age")],
    ]
    detail_table = Table(detail_rows, colWidths=[89 * mm, 89 * mm], repeatRows=1)
    detail_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0E7C86")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 10.5),
                ("ALIGN", (1, 0), (1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B0BEC5")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F7F7")]),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(detail_table)

    story.append(Paragraph("Health Suggestion", heading_style))
    story.append(Paragraph(escape(suggestion_for(probability)), normal_style))
    story.append(Spacer(1, 7 * mm))

    team_text = "Project Team: " + ", ".join(name for name, _ in TEAM_MEMBERS)
    story.append(Paragraph(escape(team_text), small_style))
    story.append(Paragraph(f"Project Guide: {escape(PROJECT_GUIDE)} | Galgotias University", small_style))
    story.append(Spacer(1, 3 * mm))
    story.append(
        Paragraph(
            "Educational Machine Learning project only. This report is not a medical diagnosis. "
            "Please consult a qualified doctor for proper testing and treatment.",
            small_style,
        )
    )

    document.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ----------------------------------------------------------------------------
# User interface helpers
# ----------------------------------------------------------------------------

def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #07182E 0%, #0B2A4A 48%, #073B3A 100%);
        }
        .block-container {
            max-width: 1220px;
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        h1, h2, h3, h4, p, label, .stMarkdown, .stCaption {
            color: #F4F8FB !important;
        }
        .hero {
            background: linear-gradient(120deg, rgba(18,53,91,.96), rgba(14,124,134,.92));
            border: 1px solid rgba(255,255,255,.20);
            border-radius: 24px;
            padding: 30px 34px;
            box-shadow: 0 18px 45px rgba(0,0,0,.28);
            margin-bottom: 20px;
        }
        .hero h1 {
            font-size: 3rem;
            line-height: 1.05;
            margin: 0 0 10px 0;
        }
        .hero p {
            font-size: 1.08rem;
            color: #D9F3EE !important;
            margin: 0;
        }
        .badge-row { margin-top: 18px; }
        .badge {
            display: inline-block;
            background: rgba(255,255,255,.14);
            border: 1px solid rgba(255,255,255,.25);
            border-radius: 999px;
            padding: 6px 12px;
            margin: 0 7px 7px 0;
            font-size: .88rem;
            font-weight: 600;
        }
        .glass-card {
            background: rgba(255,255,255,.08);
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 18px;
            padding: 18px 20px;
            margin-bottom: 16px;
        }
        .result-good, .result-medium, .result-bad {
            border-radius: 18px;
            padding: 22px;
            text-align: center;
            margin: 16px 0;
            box-shadow: 0 12px 30px rgba(0,0,0,.22);
        }
        .result-good { background: linear-gradient(120deg, #137333, #1B8A4B); }
        .result-medium { background: linear-gradient(120deg, #9A6200, #C47A00); }
        .result-bad { background: linear-gradient(120deg, #8C1D18, #B3261E); }
        .result-good h2, .result-medium h2, .result-bad h2 {
            color: white !important;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            background: rgba(255,255,255,.09);
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 16px;
            padding: 14px 16px;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] div {
            color: #F4F8FB !important;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] {
            background: rgba(4, 22, 40, .96);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def friendly_records_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    display = df.copy()
    display["Diabetes Probability"] = (pd.to_numeric(display["diabetes_probability"], errors="coerce") * 100).round(1).astype(str) + "%"
    display = display.rename(
        columns={
            "id": "ID",
            "created_at": "Date & Time",
            "patient_name": "Patient Name",
            "pregnancies": "Pregnancies",
            "glucose": "Glucose",
            "blood_pressure": "Blood Pressure",
            "skin_thickness": "Skin Thickness",
            "insulin": "Insulin",
            "bmi": "BMI",
            "diabetes_pedigree_function": "Pedigree Function",
            "age": "Age",
            "model_name": "Model",
            "risk_level": "Risk",
            "result": "Result",
        }
    )
    columns = [
        "ID", "Date & Time", "Patient Name", "Glucose", "Blood Pressure", "BMI", "Age",
        "Model", "Diabetes Probability", "Risk", "Result",
    ]
    return display[columns]


def record_label(row: pd.Series) -> str:
    return f"#{row['id']} — {row['patient_name']} — {row['created_at']} — {row['result']}"


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="🩺", layout="wide")
    apply_custom_css()

    models, metrics, feature_importance = train_models()
    records_df, storage_label, storage_warning = load_records()
    best_model_row = metrics.iloc[0]

    with st.sidebar:
        st.header("🩺 Diabetes Predictor")
        st.write("Machine Learning based diabetes risk prediction system.")
        st.divider()
        st.subheader("👥 Project Team")
        for name, roll_no in TEAM_MEMBERS:
            st.write(f"**{name}**")
            st.caption(roll_no)
        st.write(f"**Guide:** {PROJECT_GUIDE}")
        st.divider()
        st.subheader("🗄️ Data Storage")
        st.write(f"Active storage: **{storage_label}**")
        st.write(f"Saved patient records: **{len(records_df)}**")
        if storage_label == "Supabase cloud database":
            st.success("Permanent cloud storage is active.")
        else:
            st.info(
                "Local SQLite storage is active. On your computer, records remain saved. "
                "For permanent storage on Streamlit Cloud, connect Supabase using README.md."
            )
        if storage_warning:
            st.warning(storage_warning)
        st.divider()
        st.caption("Educational project only — not medical advice.")

    st.markdown(
        """
        <div class="hero">
            <h1>🩺 Diabetes Predictor</h1>
            <p>Select any one of the three Machine Learning models, enter patient details,
            check diabetes risk, save the record and download an attractive PDF report.</p>
            <div class="badge-row">
                <span class="badge">3 ML Models</span>
                <span class="badge">Patient Records</span>
                <span class="badge">Delete Records</span>
                <span class="badge">PDF Report</span>
                <span class="badge">Model Comparison</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Dataset Patients", "768")
    metric_col2.metric("ML Models", "3")
    metric_col3.metric("Best Model", str(best_model_row["Model"]))
    metric_col4.metric("Saved Records", len(records_df))

    predict_tab, records_tab, comparison_tab, about_tab = st.tabs(
        ["🔍 Predict Diabetes", "🗄️ Patient Records", "📊 Model Comparison", "ℹ️ About Project"]
    )

    # ---------------------------------------------------------------- Predict
    with predict_tab:
        st.subheader("1. Select Machine Learning Model")
        model_names = list(models.keys())
        accuracy_by_model = dict(zip(metrics["Model"], metrics["Accuracy"]))

        selected_model = st.selectbox(
            "Choose one model for prediction",
            options=model_names,
            index=model_names.index("Random Forest"),
            format_func=lambda name: f"{name} — Accuracy {accuracy_by_model[name] * 100:.1f}%",
        )

        model_descriptions = {
            "Logistic Regression": "Simple and fast model. It calculates diabetes probability using a mathematical formula.",
            "Random Forest": "Uses many decision trees and majority voting. It gives the best accuracy in this project.",
            "SVM": "Support Vector Machine. It separates diabetic and non-diabetic patients using a boundary.",
        }
        st.info(model_descriptions[selected_model])

        st.subheader("2. Enter Patient Details")
        with st.form("prediction_form"):
            left_col, right_col = st.columns(2)
            with left_col:
                patient_name = st.text_input("Patient Name", placeholder="Example: Rahul Kumar")
                pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2, step=1)
                glucose = st.number_input("Glucose (mg/dL)", min_value=40, max_value=300, value=120, step=1)
                blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=30, max_value=160, value=70, step=1)
                skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=25, step=1)
            with right_col:
                insulin = st.number_input("Insulin (µU/mL)", min_value=0, max_value=900, value=80, step=1)
                bmi = st.number_input("BMI", min_value=10.0, max_value=70.0, value=28.5, step=0.1)
                pedigree = st.number_input(
                    "Diabetes Pedigree Function",
                    min_value=0.0,
                    max_value=3.0,
                    value=0.45,
                    step=0.01,
                )
                age = st.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)
                save_this_record = st.checkbox("Save this patient record", value=True)

            predict_button = st.form_submit_button(
                "🔍 Predict Diabetes",
                type="primary",
                width="stretch",
            )

        if predict_button:
            input_values = {
                "Pregnancies": pregnancies,
                "Glucose": glucose,
                "BloodPressure": blood_pressure,
                "SkinThickness": skin_thickness,
                "Insulin": insulin,
                "BMI": bmi,
                "DiabetesPedigreeFunction": pedigree,
                "Age": age,
            }
            input_df = pd.DataFrame([input_values], columns=FEATURES)
            all_predictions = predict_with_all_models(models, input_df)
            selected_prediction = next(item for item in all_predictions if item["Model"] == selected_model)
            probability = float(selected_prediction["Diabetes Probability"])

            record = {
                "created_at": datetime.now().strftime("%d-%m-%Y %H:%M"),
                "patient_name": patient_name.strip() or "Patient",
                "pregnancies": int(pregnancies),
                "glucose": float(glucose),
                "blood_pressure": float(blood_pressure),
                "skin_thickness": float(skin_thickness),
                "insulin": float(insulin),
                "bmi": float(bmi),
                "diabetes_pedigree_function": float(pedigree),
                "age": int(age),
                "model_name": selected_model,
                "diabetes_probability": probability,
                "risk_level": selected_prediction["Risk Level"],
                "result": selected_prediction["Result"],
            }

            save_message = None
            save_warning = None
            if save_this_record:
                record, used_storage, save_warning = save_record(record)
                save_message = f"Record saved successfully in {used_storage}."

            st.session_state["last_record"] = record
            st.session_state["last_predictions"] = all_predictions
            st.session_state["last_save_message"] = save_message
            st.session_state["last_save_warning"] = save_warning
            # Reload once so the sidebar count and Patient Records tab include
            # the record that was just saved.
            st.rerun()

        last_record = st.session_state.get("last_record")
        if last_record:
            probability = float(last_record["diabetes_probability"])
            result = str(last_record["result"])
            risk = str(last_record["risk_level"])
            css_class = "result-bad" if result == "LIKELY DIABETIC" else "result-medium" if risk == "MEDIUM" else "result-good"
            icon = "⚠️" if result == "LIKELY DIABETIC" else "✅"

            st.markdown(
                f'<div class="{css_class}"><h2>{icon} {result}</h2></div>',
                unsafe_allow_html=True,
            )

            result_col1, result_col2, result_col3 = st.columns(3)
            result_col1.metric("Diabetes Probability", f"{probability * 100:.1f}%")
            result_col2.metric("Risk Level", risk)
            result_col3.metric("Model Used", str(last_record["model_name"]))
            st.progress(probability, text="Diabetes Probability")
            st.info("Suggestion: " + suggestion_for(probability))

            if st.session_state.get("last_save_message"):
                st.success(st.session_state["last_save_message"])
            if st.session_state.get("last_save_warning"):
                st.warning(st.session_state["last_save_warning"])

            st.subheader("All 3 Models Result for This Patient")
            predictions_df = pd.DataFrame(st.session_state.get("last_predictions", []))
            if not predictions_df.empty:
                predictions_display = predictions_df.copy()
                predictions_display["Diabetes Probability"] = (
                    predictions_display["Diabetes Probability"] * 100
                ).round(1).astype(str) + "%"
                st.dataframe(predictions_display, width="stretch", hide_index=True)

            st.subheader("Download Patient Report")
            selected_accuracy = float(accuracy_by_model.get(str(last_record["model_name"]), 0))
            pdf_bytes = generate_pdf_report(last_record, model_accuracy=selected_accuracy)
            safe_name = str(last_record["patient_name"]).strip().replace(" ", "_") or "Patient"
            st.download_button(
                "⬇️ Download Attractive PDF Report",
                data=pdf_bytes,
                file_name=f"Diabetes_Report_{safe_name}.pdf",
                mime="application/pdf",
                type="primary",
                width="stretch",
            )

    # ---------------------------------------------------------------- Records
    with records_tab:
        st.subheader("🗄️ Stored Patient Records")
        st.write(f"Storage: **{storage_label}** · Total records: **{len(records_df)}**")

        if records_df.empty:
            st.info("No patient record is saved yet. Make a prediction and keep 'Save this patient record' selected.")
        else:
            search_text = st.text_input("Search by patient name", placeholder="Type patient name")
            filter_col1, filter_col2 = st.columns(2)
            with filter_col1:
                model_filter = st.selectbox("Filter by model", ["All Models"] + sorted(records_df["model_name"].dropna().unique().tolist()))
            with filter_col2:
                result_filter = st.selectbox("Filter by result", ["All Results"] + sorted(records_df["result"].dropna().unique().tolist()))

            filtered_df = records_df.copy()
            if search_text.strip():
                filtered_df = filtered_df[
                    filtered_df["patient_name"].astype(str).str.contains(search_text.strip(), case=False, na=False)
                ]
            if model_filter != "All Models":
                filtered_df = filtered_df[filtered_df["model_name"] == model_filter]
            if result_filter != "All Results":
                filtered_df = filtered_df[filtered_df["result"] == result_filter]

            st.dataframe(friendly_records_df(filtered_df), width="stretch", hide_index=True)

            csv_bytes = records_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Download All Records (CSV)",
                data=csv_bytes,
                file_name="diabetes_patient_records.csv",
                mime="text/csv",
                width="stretch",
            )

            st.divider()
            st.subheader("Download Report of a Saved Patient")
            report_options = {record_label(row): row.to_dict() for _, row in records_df.iterrows()}
            selected_report_label = st.selectbox("Select patient record", list(report_options.keys()))
            selected_saved_record = report_options[selected_report_label]
            saved_accuracy = float(accuracy_by_model.get(str(selected_saved_record.get("model_name")), 0))
            saved_pdf = generate_pdf_report(selected_saved_record, model_accuracy=saved_accuracy)
            safe_saved_name = str(selected_saved_record.get("patient_name") or "Patient").replace(" ", "_")
            st.download_button(
                "⬇️ Download Selected Patient PDF Report",
                data=saved_pdf,
                file_name=f"Diabetes_Report_{safe_saved_name}.pdf",
                mime="application/pdf",
                width="stretch",
            )

            st.divider()
            st.subheader("Delete Selected Records")
            delete_options = {record_label(row): int(row["id"]) for _, row in records_df.iterrows()}
            selected_delete_labels = st.multiselect(
                "Select records you want to delete",
                options=list(delete_options.keys()),
            )
            if st.button(
                "🗑️ Delete Selected Records",
                disabled=not selected_delete_labels,
                width="stretch",
            ):
                ids_to_delete = [delete_options[label] for label in selected_delete_labels]
                _, delete_warning = delete_records(ids_to_delete)
                if delete_warning:
                    st.error(delete_warning)
                else:
                    st.success(f"{len(ids_to_delete)} record(s) deleted successfully.")
                    st.rerun()

            st.divider()
            st.subheader("⚠️ Delete All Records")
            confirm_delete_all = st.checkbox("I understand that all saved patient records will be deleted.")
            if st.button(
                "🗑️ Delete All Records",
                disabled=not confirm_delete_all,
                width="stretch",
            ):
                _, delete_warning = delete_all_records()
                if delete_warning:
                    st.error(delete_warning)
                else:
                    st.success("All patient records deleted successfully.")
                    st.rerun()

    # ------------------------------------------------------------- Comparison
    with comparison_tab:
        st.subheader("📊 Three Models Comparison")
        metrics_display = metrics.copy()
        for column in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]:
            metrics_display[column] = (metrics_display[column] * 100).round(1).astype(str) + "%"
        st.dataframe(metrics_display, width="stretch", hide_index=True)

        st.subheader("Accuracy Comparison")
        accuracy_chart = metrics.set_index("Model")[["Accuracy"]] * 100
        st.bar_chart(accuracy_chart)

        st.subheader("⭐ Important Medical Features")
        st.write("Random Forest feature importance shows which details affect the prediction most.")
        importance_chart = feature_importance.sort_values(ascending=True)
        st.bar_chart(importance_chart)

        st.markdown(
            """
            <div class="glass-card">
                <h3>How the models work</h3>
                <p><b>Logistic Regression:</b> Calculates probability using a mathematical formula.</p>
                <p><b>Random Forest:</b> Many decision trees vote together, and the majority answer becomes final.</p>
                <p><b>SVM:</b> Draws a boundary between diabetic and non-diabetic patient patterns.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------ About
    with about_tab:
        st.subheader("ℹ️ About This Project")
        st.markdown(
            """
            <div class="glass-card">
                <h3>Diabetes Predictor</h3>
                <p>This project predicts diabetes risk from eight medical details using
                Logistic Regression, Random Forest and SVM models. The user can select
                any one model, save patient records, delete unwanted records and download
                a professional PDF report.</p>
                <p><b>Dataset:</b> Pima Indians Diabetes Dataset (768 patients)</p>
                <p><b>Features:</b> Pregnancies, Glucose, Blood Pressure, Skin Thickness,
                Insulin, BMI, Diabetes Pedigree Function and Age</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.subheader("👥 Project Team")
        team_df = pd.DataFrame(TEAM_MEMBERS, columns=["Student Name", "Roll Number"])
        st.dataframe(team_df, width="stretch", hide_index=True)
        st.write(f"**Project Guide:** {PROJECT_GUIDE}")
        st.write("**University:** Galgotias University")
        st.write("**Course:** BCA (AI-ML)")

        st.subheader("🗄️ Permanent Data Storage")
        st.write(
            "When Supabase is connected through Streamlit Secrets, patient records remain "
            "in the cloud database even if the Streamlit app is restarted or removed. "
            "Without Supabase, the app uses a local SQLite database. Local storage is "
            "permanent on your own computer, but Streamlit Community Cloud may reset local "
            "files when the app is redeployed or restarted."
        )
        st.warning(
            "This is an educational project. Do not enter real sensitive patient information "
            "in a public demo. The prediction is not a medical diagnosis."
        )

    st.caption(
        "Built with Streamlit · Logistic Regression · Random Forest · SVM · scikit-learn | "
        "Educational project only — not medical advice."
    )


if __name__ == "__main__":
    main()
