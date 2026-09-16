# ============================================================
# RAIL-MIND - Intelligent Railway Maintenance Decision System
# Single-file backend: ML + Ollama AI + OR-Tools planning
# ============================================================

import os
import json
import re
import pickle
import urllib.request
import urllib.error

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except Exception:
    ORTOOLS_AVAILABLE = False


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cleandata.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "riskmodel.pkl")


# ------------------------------------------------------------
# OLLAMA CONFIGURATION
# ------------------------------------------------------------
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "llama3.2"
OLLAMA_TIMEOUT = 120
AI_CACHE = {}
FLEET_AI_CACHE = None

# User-request context is deliberately kept separate from the railway dataset.
# The generative AI uses it as additional decision input, while the ML model
# continues to use the validated numerical railway features.
LAST_USER_REQUEST = {}

FEATURE_COLUMNS = [
    "track_condition",
    "defect_severity",
    "train_traffic",
    "maintenance_duration",
    "available_window",
]


# ============================================================
# DATA LOADING
# ============================================================

def _severity_to_number(value):
    text = str(value or "").strip().lower()
    if "critical" in text:
        return 4
    if "high" in text:
        return 3
    if "medium" in text:
        return 2
    if "low" in text:
        return 1
    try:
        return int(np.clip(float(value), 1, 4))
    except (TypeError, ValueError):
        return 2


def _risk_words_from_source(severity, traffic_signal):
    """Use the supplied CSV severity as the human-readable risk authority."""
    sev = _severity_to_number(severity)
    if sev >= 4:
        return "CRITICAL"
    if sev == 3:
        return "HIGH"
    if sev == 2:
        return "MEDIUM"
    return "LOW"


def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    # Read every source field as text so the UI preserves the uploaded CSV values exactly.
    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    if raw.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["block_id", "section", "risk_score"])

    # The new SIH CSV is the ONLY source dataset. The old synthetic block schema
    # is no longer required; its railway fields are derived from this CSV.
    required = [
        "Train No", "Train Name", "Station Code", "Station Name",
        "Arrival time", "Departure Time", "Source Station", "Destination Station",
        "equipment", "maintenance work", "maintenance department",
        "traffic signal", "severity", "maintenance date",
        "maintenance work start", "maintenance work end",
    ]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("Missing columns in the supplied cleandata.csv: " + ", ".join(missing))

    df = raw.copy()
    df["input_order"] = np.arange(len(df))
    df["block_id"] = [f"B{i:03d}" for i in range(1, len(df) + 1)]
    df["section"] = df["Station Name"].fillna(df["Station Code"]).astype(str).str.strip()
    df["track_condition"] = 2
    df["defect_severity"] = df["severity"].apply(_severity_to_number).astype(int)
    df["train_traffic"] = pd.to_numeric(df["traffic signal"], errors="coerce").fillna(0).clip(0, 500)

    def estimate_maintenance_hours(row):
        # Train Arrival/Departure are train movement times. They are never used
        # as maintenance hours. Maintenance planning has its own possession window.
        work = str(row.get("maintenance work", "")).lower()
        equipment = str(row.get("equipment", "")).lower()
        severity = _severity_to_number(row.get("severity", ""))

        if any(k in work for k in ("welding", "replacement", "replace", "repair", "rectif", "major")):
            base = 3.0
        elif any(k in work for k in ("inspection", "inspect", "testing", "test", "measurement", "verification", "verify")):
            base = 2.0
        elif any(k in equipment for k in ("welding", "ultrasonic", "flaw", "overhead", "ohe")):
            base = 2.5
        else:
            base = 2.0

        if severity >= 4:
            base += 0.5
        return float(np.clip(base, 1.0, 6.0))

    def explicit_work_duration(row):
        start = _parse_clock_hour(row.get("maintenance work start", ""))
        end = _parse_clock_hour(row.get("maintenance work end", ""))
        if start is None or end is None:
            return estimate_maintenance_hours(row)
        if end > start:
            return round(end - start, 2)
        if end < start:
            return round((24.0 - start) + end, 2)
        return estimate_maintenance_hours(row)

    df["maintenance_duration"] = df.apply(explicit_work_duration, axis=1)

    # IMPORTANT: Arrival/Departure are TRAIN MOVEMENT times, not maintenance
    # times.  For each station/day, maintenance is allowed during the 24-hour
    # day EXCEPT while that train is travelling through the selected station.
    # Example: train movement 14:00-16:00 => maintenance capacity is 22 hours
    # (00:00-14:00 and 16:00-24:00).  The two intervals are kept separately so
    # the optimizer can never place maintenance inside the train movement.
    # _parse_clock_hour is defined later in this file, so use a local parser
    # here during loading.
    def local_clock(value):
        try:
            text = str(value).strip()
            parts = text.split(":")
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return None

    def free_intervals_local(row):
        arr = local_clock(row.get("Arrival time", ""))
        dep = local_clock(row.get("Departure Time", ""))
        if arr is None or dep is None or arr == dep:
            return [(0.0, 24.0)]
        if dep > arr:
            return [(0.0, arr), (dep, 24.0)]
        return [(dep, arr)]

    df["maintenance_free_intervals"] = df.apply(
        lambda r: json.dumps(free_intervals_local(r))
    , axis=1)
    df["train_movement_hours"] = df.apply(
        lambda r: max(0.0, 24.0 - sum(b-a for a,b in free_intervals_local(r)))
    , axis=1)
    # Fixed railway possession window: every train has 16 hours available for
    # maintenance planning. Arrival/Departure describe train movement only and
    # are never subtracted from the possession window.
    df["maintenance_window_hours"] = 16.0
    df["available_window"] = 16.0
    if "maintenance window" not in df.columns:
        df["maintenance window"] = "16"
    else:
        df["maintenance window"] = "16"
    df["maintenance_work_start_hour"] = df["maintenance work start"].apply(_parse_clock_hour)
    df["maintenance_work_end_hour"] = df["maintenance work end"].apply(_parse_clock_hour)

    # Internal numerical risk is retained only for ML computation. The UI uses
    # risk_level words and never exposes percentages.
    traffic_component = (df["train_traffic"] / 3.0).clip(0, 35)
    severity_component = df["defect_severity"] * 18.0
    df["risk_score"] = (severity_component + traffic_component).clip(0, 100).round(1)

    df["equipment_category"] = df["equipment"].fillna("").astype(str)
    df["available_equipment"] = df["equipment"].fillna("").astype(str)
    df["department"] = df["maintenance department"].fillna("Maintenance Engineering").astype(str)
    df["problem_description"] = df["maintenance work"].fillna("").astype(str)
    df["maintenance_location"] = df["Station Name"].fillna(df["Station Code"]).astype(str)
    df["maintenance_date"] = df["maintenance date"].fillna("").astype(str)

    # Preserve request workflow metadata already stored in cleandata.csv.
    if "is_user_request" in df.columns:
        df["is_user_request"] = (
            df["is_user_request"].astype(str).str.strip().str.lower()
            .isin({"true", "1", "yes"})
        )
    else:
        df["is_user_request"] = False

    if "requested_by" not in df.columns:
        df["requested_by"] = "CSV DATA"
    else:
        df["requested_by"] = (
            df["requested_by"].replace("", np.nan).fillna("CSV DATA").astype(str)
        )

    if "request_status" not in df.columns:
        df["request_status"] = ""
    if "admin_decision" not in df.columns:
        df["admin_decision"] = ""
    if "request_id" not in df.columns:
        df["request_id"] = ""
    if "request_submitted_at" not in df.columns:
        df["request_submitted_at"] = ""
    if "admin_decision_at" not in df.columns:
        df["admin_decision_at"] = ""

    df["preferred_day"] = 0
    df["preferred_start_hour"] = 0.0
    df["observed_risk"] = df["risk_score"]

    return df.reset_index(drop=True)


# ============================================================
# MACHINE LEARNING MODEL
# ============================================================


def create_training_data(df):
    """
    The supplied CSV is a small simulated SIH demo dataset.
    We augment it to make a stable demonstration training set.
    The original risk_score values remain part of the training data.
    """

    # A newly added block is allowed into the planning fleet immediately,
    # but it must not become a fake ML training label when no observed risk
    # was supplied. Existing CSV-labelled rows remain the training source.
    training_df = df.copy()
    if "is_user_request" in training_df.columns:
        eligible = ~(
            training_df["is_user_request"].fillna(False).astype(bool)
            & (pd.to_numeric(training_df["risk_score"], errors="coerce").fillna(0) <= 0)
        )
        training_df = training_df.loc[eligible].copy()

    x_base = training_df[FEATURE_COLUMNS].astype(float).copy()
    y_base = training_df["risk_score"].astype(float).copy()

    x_parts = [x_base]
    y_parts = [y_base]

    rng = np.random.default_rng(42)

    for _ in range(200):
        x = x_base.copy()

        x["train_traffic"] = (
            x["train_traffic"] + rng.normal(0, 8, len(x))
        ).clip(20, 300)

        x["maintenance_duration"] = (
            x["maintenance_duration"] + rng.normal(0, 0.30, len(x))
        ).clip(1, 12)

        x["available_window"] = (
            x["available_window"] + rng.normal(0, 0.35, len(x))
        ).clip(1, 12)

        x["track_condition"] = (
            x["track_condition"]
            + rng.choice([-1, 0, 0, 0, 1], len(x))
        ).clip(1, 3).round()

        x["defect_severity"] = (
            x["defect_severity"]
            + rng.choice([-1, 0, 0, 0, 1], len(x))
        ).clip(1, 4).round()

        # Synthetic demo target with controlled noise.
        y = (
            x["track_condition"] * 15.5
            + x["defect_severity"] * 15.0
            + x["train_traffic"] * 0.205
            + x["maintenance_duration"] * 1.35
            - x["available_window"] * 0.80
            + rng.normal(0, 1.8, len(x))
        ).clip(0, 100)

        x_parts.append(x)
        y_parts.append(pd.Series(y, index=x.index))

    return (
        pd.concat(x_parts, ignore_index=True),
        pd.concat(y_parts, ignore_index=True),
    )


def train_risk_model(df):
    """Train and save the Random Forest risk model."""

    x_train, y_train = create_training_data(df)

    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(x_train, y_train)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return model


def load_or_train_model(df):
    """Load a valid model, but retrain when the CSV has changed.

    This keeps the Random Forest tied to the actual current cleandata.csv.
    It also automatically recovers from the earlier empty/corrupt pickle.
    """

    try:
        if not os.path.exists(MODEL_PATH):
            return train_risk_model(df)

        if os.path.getsize(MODEL_PATH) < 1000:
            return train_risk_model(df)

        # A newly added/updated block changes the CSV. Retrain so the next
        # planning run uses the latest persisted dataset.
        if os.path.getmtime(DATA_PATH) > os.path.getmtime(MODEL_PATH):
            return train_risk_model(df)

        model = joblib.load(MODEL_PATH)

        # Support both the current model object and accidental wrapped models.
        if isinstance(model, dict) and "model" in model:
            model = model["model"]

        if not hasattr(model, "predict"):
            return train_risk_model(df)

        if getattr(model, "n_features_in_", 0) != len(FEATURE_COLUMNS):
            return train_risk_model(df)

        return model

    except (
        EOFError,
        ValueError,
        OSError,
        ImportError,
        AttributeError,
        TypeError,
        pickle.UnpicklingError,
    ):
        return train_risk_model(df)
    except Exception:
        return train_risk_model(df)


def predict_ml_risk(df, model):
    x = df[FEATURE_COLUMNS].astype(float)
    df["ml_risk"] = np.clip(
        model.predict(x), 0, 100
    ).round(1)
    return df


# ============================================================
# RISK CLASSIFICATION
# ============================================================


def get_risk_level(risk):
    if risk >= 90:
        return "CRITICAL"
    if risk >= 75:
        return "HIGH"
    if risk >= 45:
        return "MEDIUM"
    return "LOW"


def calculate_due_days(risk):
    if risk >= 95:
        return 0
    if risk >= 90:
        return 1
    if risk >= 85:
        return 2
    if risk >= 75:
        return 3
    if risk >= 65:
        return 5
    if risk >= 50:
        return 7
    if risk >= 35:
        return 14
    return 21


def maintenance_period(days):
    if days == 0:
        return "TODAY"
    if days == 1:
        return "TOMORROW"
    if days <= 7:
        return "THIS WEEK"
    if days <= 30:
        return "THIS MONTH"
    return "NEXT MONTH"


def add_time_intelligence(df):
    df["remainingtime"] = (
        df["available_window"] - df["maintenance_duration"]
    ).clip(lower=0).round(1)

    df["timeusage"] = np.where(
        df["available_window"] > 0,
        df["maintenance_duration"]
        / df["available_window"] * 100,
        100,
    )

    df["timeusage"] = df["timeusage"].clip(0, 100).round(1)
    return df


# ============================================================
# OLLAMA HELPERS
# ============================================================


def clean_json_text(text):
    """Extract JSON if the model surrounds it with accidental markdown."""

    text = str(text).strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.I).strip()
        text = re.sub(r"```$", "", text).strip()

    first = text.find("{")
    last = text.rfind("}")

    if first >= 0 and last > first:
        return text[first:last + 1]

    return text


def ollama_generate(prompt, temperature=0.1):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": temperature,
        },
        "keep_alive": "10m",
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=OLLAMA_TIMEOUT,
    ) as response:
        body = json.loads(
            response.read().decode("utf-8")
        )

    raw = body.get("response", "{}")
    return json.loads(clean_json_text(raw))


# ============================================================
# DEPARTMENT-SPECIFIC MAINTENANCE WORK
# ============================================================


def department_specific_plan(department, problem="", severity=""):
    """Return practical work and equipment for the requesting railway department."""
    dept = str(department or "").lower()
    text = str(problem or "").lower()

    if "signal" in dept or "telecommunication" in dept or "s&t" in dept:
        if "cable" in text or "communication" in text:
            action = "Test signal/telecommunication cable continuity, locate the fault, repair the affected cable and verify communication."
            equipment = "Cable fault locator + insulation tester (megger) + digital multimeter + cable testing kit"
        elif "axle" in text:
            action = "Inspect and test the axle-counter detection section, check sensors and connections, then verify train detection."
            equipment = "Axle-counter test set + digital multimeter + insulation tester + test leads"
        elif "point" in text or "point machine" in text:
            action = "Inspect and test the point machine, check detection and locking, adjust the mechanism and perform functional testing."
            equipment = "Point-machine test kit + digital multimeter + insulation tester + mechanical adjustment tools"
        else:
            action = "Inspect the signalling equipment, test circuits and interlocking inputs, rectify the fault and complete functional verification."
            equipment = "Signal test lamp + digital multimeter + insulation tester + relay/interlocking test kit"
        return action, equipment, "Signal & Telecommunication"

    if "traction" in dept:
        if "ohe" in text or "overhead" in text or "catenary" in text or "pantograph" in text:
            action = "Inspect the OHE/catenary system, check contact wire and fittings, rectify the defect and verify safe electrical clearance."
            equipment = "OHE inspection trolley + insulation tester + voltage detector + torque wrench + safety earthing kit"
        elif "cable" in text or "feeder" in text or "electrical" in text:
            action = "Inspect the traction power circuit, test cable insulation and continuity, rectify the fault and verify the feeder circuit."
            equipment = "Insulation tester (megger) + digital multimeter + clamp meter + cable testing kit"
        else:
            action = "Carry out traction electrical inspection, identify the defective component, perform corrective maintenance and complete safety testing."
            equipment = "Traction inspection kit + insulation tester + digital multimeter + clamp meter + insulated hand tools"
        return action, equipment, "Traction"

    # Maintenance Engineering / permanent-way work
    if "geometry" in text or "alignment" in text or "level" in text:
        action = "Inspect track geometry and alignment, measure the defect, carry out corrective track maintenance and verify the geometry after work."
        equipment = "Track geometry trolley + digital track gauge + tamping tools + measuring kit"
    elif "rail" in text or "crack" in text or "flaw" in text:
        action = "Inspect the rail for defects, perform rail-flaw testing, isolate the defective location and carry out the required corrective repair."
        equipment = "Rail flaw detector + ultrasonic testing unit + track inspection trolley + rail maintenance tools"
    elif "sleeper" in text or "ballast" in text or "fastening" in text:
        action = "Inspect sleepers, ballast and rail fastenings, replace or correct defective components and verify track stability."
        equipment = "Track inspection trolley + sleeper/fastening tools + ballast regulator tools + hydraulic rail tools"
    else:
        action = "Inspect the track section, identify the defective component, perform corrective track maintenance and complete a post-maintenance safety inspection."
        equipment = "Track inspection trolley + track gauge + rail maintenance tools + hydraulic maintenance kit"
    return action, equipment, "Maintenance Engineering"


# ============================================================
# AI DECISION FALLBACK
# ============================================================


def fallback_block_decision(row):
    risk = float(row["ml_risk"])
    duration = float(row["maintenance_duration"])
    window = float(row["available_window"])
    remaining = max(0.0, window - duration)

    if risk >= 90:
        priority = "CRITICAL"
        opportunity = "Immediate corrective maintenance window"
        action = "Detailed track inspection followed by corrective maintenance"
        equipment = "Track geometry trolley + rail flaw detection equipment"
    elif risk >= 75:
        priority = "HIGH"
        opportunity = "High-priority preventive maintenance window"
        action = "Targeted track inspection and preventive maintenance"
        equipment = "Track inspection trolley + portable measurement equipment"
    elif risk >= 45:
        priority = "MEDIUM"
        opportunity = "Planned preventive maintenance window"
        action = "Routine inspection and preventive maintenance"
        equipment = "Track inspection trolley + standard maintenance tools"
    else:
        priority = "LOW"
        opportunity = "Routine monitoring opportunity"
        action = "Condition monitoring and routine inspection"
        equipment = "Routine track inspection equipment"

    return {
        "ai_risk_score": round(risk, 1),
        "ai_priority_score": round(risk, 1),
        "opportunity": opportunity,
        "recommended_action": action,
        "equipment": equipment,
        "department": "Engineering",
        "location": str(row["section"]),
        "preferred_day": 0,
        "preferred_start_hour": 0,
        "priority": priority,
        "operational_impact": (
            "Use the available maintenance block while minimizing interference "
            "with train operations."
        ),
        "reason": (
            f"The ML model classifies the task as {get_risk_level(risk)} risk. "
            f"The task requires {duration:g} hours inside a {window:g}-hour "
            f"maintenance window, leaving {remaining:g} hours of buffer."
        ),
        "ai_status": "Fallback - Ollama unavailable",
    }


# ============================================================
# SINGLE-BLOCK OLLAMA AI DECISION
# ============================================================


def call_ollama_for_block(row):
    key = tuple(
        str(row[c])
        for c in [
            "block_id",
            "ml_risk",
            "track_condition",
            "defect_severity",
            "train_traffic",
            "maintenance_duration",
            "available_window",
        ]
    )

    if key in AI_CACHE:
        return AI_CACHE[key]

    duration = float(row["maintenance_duration"])
    window = float(row["available_window"])
    ml_risk = float(row["ml_risk"])

    prompt = f"""
You are the core generative AI decision engine of RAIL-MIND.
This is a simulated railway-maintenance demonstration. Never claim live access
or real Indian Railways operational data.

Your job is to make an actual maintenance decision for ONE railway block.
Do not merely explain the ML prediction. Decide the best maintenance task,
priority, equipment, responsible department, exact maintenance location,
and preferred day/time for the task.

INPUT
Block: {row['block_id']}
Section/location: {row['section']}
Track condition level: {row['track_condition']} / 3
Defect severity level: {row['defect_severity']} / 4
Train traffic: {row['train_traffic']}
Required maintenance duration: {duration} hours
Available maintenance window: {window} hours
Machine-learning risk class: {get_risk_level(ml_risk)}

DECISION RULES
1. Produce an independent AI risk assessment from the asset condition,
   defect severity, traffic, duration and available window.
2. Use the ML risk as evidence, not as the only answer.
3. ai_risk_score must be 0-100.
4. ai_priority_score must be 0-100.
5. Choose realistic railway maintenance equipment.
6. Choose a responsible department such as Engineering, Traction Distribution,
   or Signal & Telecommunication when appropriate.
7. Location must identify the actual section supplied in the input.
8. The maintenance task must fit inside the {window}-hour available window.
9. preferred_start_hour must be between 0 and {max(0.0, window-duration)}.
10. preferred_day must be 0-6, where 0 is the earliest planning day.
11. CRITICAL/HIGH blocks should normally receive earlier planning priority.
12. Explain WHY the AI selected the action.

Return ONLY JSON with exactly this structure:
{{
  "ai_risk_score": 0,
  "ai_priority_score": 0,
  "opportunity": "...",
  "recommended_action": "...",
  "equipment": "...",
  "department": "...",
  "location": "...",
  "preferred_day": 0,
  "preferred_start_hour": 0,
  "priority": "CRITICAL",
  "operational_impact": "...",
  "reason": "..."
}}
"""

    try:
        result = ollama_generate(prompt, temperature=0.1)
        result["ai_status"] = "Ollama Llama 3.2 - ACTIVE"
    except Exception as exc:
        result = fallback_block_decision(row)
        result["ai_error"] = str(exc)[:200]

    AI_CACHE[key] = result
    return result


# ============================================================
# NORMALIZE AI DECISION
# ============================================================


def normalize_ai_decision(result, row):
    window = float(row["available_window"])
    duration = float(row["maintenance_duration"])
    max_start = max(0.0, window - duration)
    ml_risk = float(row["ml_risk"])

    def number(value, default):
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    ai_risk = np.clip(
        number(result.get("ai_risk_score"), ml_risk),
        0,
        100,
    )

    ai_priority = np.clip(
        number(result.get("ai_priority_score"), ai_risk),
        0,
        100,
    )

    preferred_day = int(
        np.clip(
            round(number(result.get("preferred_day"), 0)),
            0,
            6,
        )
    )

    preferred_start = np.clip(
        number(result.get("preferred_start_hour"), 0),
        0,
        max_start,
    )

    priority = str(
        result.get("priority", get_risk_level(ai_risk))
    ).upper().strip()

    if priority not in {
        "CRITICAL",
        "HIGH",
        "MEDIUM",
        "LOW",
    }:
        priority = get_risk_level(ai_risk)

    return {
        "ai_risk_score": round(float(ai_risk), 1),
        "ai_priority_score": round(float(ai_priority), 1),
        "opportunity": str(
            result.get(
                "opportunity",
                "AI-selected maintenance opportunity",
            )
        ),
        "recommended_action": str(
            result.get(
                "recommended_action",
                "Perform maintenance within the available window",
            )
        ),
        "equipment": str(
            result.get(
                "equipment",
                "Railway maintenance equipment",
            )
        ),
        "department": str(
            result.get(
                "department",
                "Engineering",
            )
        ),
        "location": str(
            result.get(
                "location",
                row["section"],
            )
        ),
        "preferred_day": preferred_day,
        "preferred_start_hour": round(float(preferred_start), 2),
        "priority": priority,
        "operational_impact": str(
            result.get(
                "operational_impact",
                "Schedule maintenance within the available block window.",
            )
        ),
        "reason": str(
            result.get(
                "reason",
                "AI evaluated condition, severity, traffic and time availability.",
            )
        ),
        "ai_status": str(
            result.get(
                "ai_status",
                "Ollama Llama 3.2 - ACTIVE",
            )
        ),
    }


# ============================================================
# FLEET-LEVEL AI BLOCK PLANNING
# ============================================================


def run_fleet_ai_planner(df, user_request=None):
    """
    Llama 3.2 sees the entire fleet and decides the strategic order.
    This is what makes RAIL-MIND a block-planning AI instead of merely
    a row-by-row recommendation system.
    """

    global FLEET_AI_CACHE

    user_request = user_request or {}
    request_signature = tuple(
        (str(k), str(v))
        for k, v in sorted(user_request.items())
    )

    signature = (request_signature, tuple(
        (
            str(row["block_id"]),
            round(float(row["ml_risk"]), 1),
            int(row["track_condition"]),
            int(row["defect_severity"]),
            int(row["train_traffic"]),
            float(row["maintenance_duration"]),
            float(row["available_window"]),
        )
        for _, row in df.iterrows()
    ))

    if FLEET_AI_CACHE and FLEET_AI_CACHE[0] == signature:
        return FLEET_AI_CACHE[1]

    records = []
    for _, row in df.iterrows():
        records.append(
            {
                "block_id": str(row["block_id"]),
                "section": str(row["section"]),
                "track_condition": int(row["track_condition"]),
                "defect_severity": int(row["defect_severity"]),
                "train_traffic": int(row["train_traffic"]),
                "maintenance_duration": float(row["maintenance_duration"]),
                "available_window": float(row["available_window"]),
                "ml_risk": float(row["ml_risk"]),
            }
        )

    prompt = f"""
You are the fleet-level generative AI planner for RAIL-MIND.
This is a simulated demonstration, not live railway operations.

You must make a strategic maintenance-priority decision for the ENTIRE fleet.
The goal is to maximize asset availability and maintenance value while giving
urgent/high-risk blocks earlier attention and respecting their maintenance
windows.

Do not simply sort by ML risk. Consider:
- track condition
- defect severity
- train traffic
- ML risk
- maintenance duration
- available window
- urgency
- operational disruption
- the user's maintenance request and constraints

USER MAINTENANCE REQUEST
{json.dumps(user_request, indent=2)}

Use the user's request as decision context. The AI must decide whether the
request is feasible, what action should actually be taken, what equipment is
needed, where it should happen, and the best maintenance time. Never blindly
copy a user preference if it conflicts with the available maintenance window.
The AI recommendation remains the decision authority for the Opportunity Radar.

For every block decide:
- AI risk score
- AI priority score
- best maintenance opportunity
- exact action
- equipment used
- responsible department
- exact section/location
- preferred planning day 0-6
- preferred start hour
- priority
- operational impact
- reason

Then return the fleet order from most important to least important.

FLEET DATA:
{json.dumps(records, indent=2)}

Return ONLY valid JSON:
{{
  "fleet_strategy": "short explanation",
  "blocks": [
    {{
      "block_id": "B001",
      "ai_risk_score": 0,
      "ai_priority_score": 0,
      "opportunity": "...",
      "recommended_action": "...",
      "equipment": "...",
      "department": "...",
      "location": "...",
      "preferred_day": 0,
      "preferred_start_hour": 0,
      "priority": "CRITICAL",
      "operational_impact": "...",
      "reason": "..."
    }}
  ]
}}
"""

    try:
        result = ollama_generate(prompt, temperature=0.1)
        blocks = result.get("blocks", [])
        if not isinstance(blocks, list) or not blocks:
            raise ValueError("Ollama returned no fleet block decisions")

        by_id = {
            str(item.get("block_id")): item
            for item in blocks
            if isinstance(item, dict) and item.get("block_id")
        }

        normalized = {}
        for _, row in df.iterrows():
            bid = str(row["block_id"])
            if bid in by_id:
                normalized[bid] = normalize_ai_decision(
                    by_id[bid], row
                )
            else:
                normalized[bid] = normalize_ai_decision(
                    fallback_block_decision(row), row
                )

        strategy = str(
            result.get(
                "fleet_strategy",
                "AI prioritized the fleet using risk, urgency, time and operational impact.",
            )
        )

        FLEET_AI_CACHE = (
            signature,
            {
                "decisions": normalized,
                "fleet_strategy": strategy,
                "status": "Ollama Llama 3.2 - ACTIVE | User request evaluated",
            },
        )
        return FLEET_AI_CACHE[1]

    except Exception as exc:
        normalized = {}
        for _, row in df.iterrows():
            normalized[str(row["block_id"])] = normalize_ai_decision(
                fallback_block_decision(row), row
            )

        result = {
            "decisions": normalized,
            "fleet_strategy": (
                "Fallback fleet planning used because the Ollama fleet decision "
                f"could not be completed: {str(exc)[:180]}"
            ),
            "status": "Fallback - Ollama unavailable",
        }

        FLEET_AI_CACHE = (signature, result)
        return result


# ============================================================
# AI COMBINED MAINTENANCE BLOCKS
# ============================================================


def build_ai_combined_blocks(df, user_request=None):
    """Form maintenance blocks strictly from the source maintenance date/time.

    The business rule is intentionally simple and strict:
      * same maintenance date + same maintenance work start + same maintenance
        work end => one combined block;
      * otherwise => separate/single blocks.

    Department, equipment and maintenance-work text are NOT used as grouping
    keys. They remain member-level information inside the combined block.
    Train Arrival/Departure are train movement times only and are never used
    for block formation.
    """
    def norm(v):
        return str(v).strip()

    records = []
    candidate_groups = {}
    for _, row in df.iterrows():
        bid = norm(row["block_id"])
        date = norm(row.get("maintenance date", ""))
        start = norm(row.get("maintenance work start", ""))
        end = norm(row.get("maintenance work end", ""))
        key = (date, start, end)
        records.append({
            "block_id": bid,
            "Train No": norm(row.get("Train No", "")),
            "Train Name": norm(row.get("Train Name", "")),
            "SEQ": norm(row.get("SEQ", "")),
            "Station Code": norm(row.get("Station Code", "")),
            "Station Name": norm(row.get("Station Name", "")),
            "Arrival time": norm(row.get("Arrival time", "")),
            "Departure Time": norm(row.get("Departure Time", "")),
            "Source Station": norm(row.get("Source Station", "")),
            "Source Station Name": norm(row.get("Source Station Name", "")),
            "Destination Station": norm(row.get("Destination Station", "")),
            "Destination Station Name": norm(row.get("Destination Station Name", "")),
            "equipment": norm(row.get("equipment", "")),
            "maintenance work": norm(row.get("maintenance work", "")),
            "maintenance department": norm(row.get("maintenance department", "")),
            "traffic signal": norm(row.get("traffic signal", "")),
            "severity": norm(row.get("severity", "")),
            "maintenance date": date,
            "maintenance work start": start,
            "maintenance work end": end,
            "maintenance_duration_hours": round(_row_duration_hours(row), 2),
        })
        candidate_groups.setdefault(key, []).append(bid)

    signature = (
        "combined-v4-date-time-only",
        json.dumps(records, sort_keys=True),
        json.dumps(user_request or {}, sort_keys=True, default=str),
    )
    if getattr(build_ai_combined_blocks, "_cache", None) and build_ai_combined_blocks._cache[0] == signature:
        return build_ai_combined_blocks._cache[1]

    # Only groups with 2+ records are candidates for combining. The AI receives
    # these candidates and is required to keep every exact date/time candidate
    # together; it may only describe the group and its department/equipment/work.
    candidate_payload = []
    for (date, start, end), ids in candidate_groups.items():
        if len(ids) < 2:
            continue
        members = [r for r in records if r["block_id"] in ids]
        candidate_payload.append({
            "maintenance_date": date,
            "maintenance_work_start": start,
            "maintenance_work_end": end,
            "member_block_ids": ids,
            "members": members,
        })

    prompt = f"""
You are RAIL-MIND's AI MAINTENANCE BLOCK FORMATION engine.

The final block rule is FIXED and MUST NOT be changed:
A combined block is formed when source records have the SAME maintenance date,
SAME maintenance work start time, and SAME maintenance work end time.
Department, equipment, station, train name, train number and maintenance work
MUST NOT be used to reject a date/time match. They are member details that must
be shown separately inside the combined block.

If a candidate has 2 members, return both. If it has 3, return all 3.
Do not split a candidate because the departments, equipment or work differ.
Records with different date/start/end are not combined.
Arrival time and Departure Time are TRAIN MOVEMENT times and are never the
maintenance interval.

For each candidate, return a short combined summary, but preserve every
member's exact department, equipment and maintenance work in the member list.

CANDIDATE GROUPS:
{json.dumps(candidate_payload, indent=2)}

Return ONLY JSON:
{{"groups":[{{
  "combined_block_name":"AI Combined Block 1",
  "common_date":"source date",
  "shared_window_start":"source start",
  "shared_window_end":"source end",
  "combined_work":"short summary",
  "combined_equipment":"short list",
  "responsible_departments":["Engineering","Traction"],
  "member_block_ids":["B001","B002"],
  "department_hours":[{{"department":"Engineering","hours":2}}],
  "parallel_departments":[]
}}]}}
"""

    ai_groups = []
    ai_status = "AI BLOCK FORMATION"
    strategy = "Blocks are formed on exact maintenance date + maintenance start + maintenance end; department, equipment and work remain member-level details."
    try:
        result = ollama_generate(prompt, temperature=0.05)
        ai_groups = result.get("groups", [])
        if not isinstance(ai_groups, list):
            raise ValueError("AI returned invalid groups")
        ai_status = "Ollama Llama 3.2 - AI BLOCK FORMATION"
        strategy = str(result.get("strategy") or strategy)
    except Exception:
        # The source date/time rule is deterministic business data. If the AI
        # cannot respond, we still preserve the required grouping rather than
        # inventing a different rule or losing records.
        ai_groups = []
        ai_status = "AI SUMMARY UNAVAILABLE - DATE/TIME BLOCK RULE APPLIED"

    row_by_id = {r["block_id"]: r for r in records}
    normalized_groups = []
    used = set()

    # Build groups from the exact date/time key. AI output is used for the
    # human-readable summary only; membership is validated against the source
    # date/time key so incompatible records can never be combined.
    ai_by_key = {}
    for g in ai_groups:
        if not isinstance(g, dict):
            continue
        ids = [norm(x) for x in g.get("member_block_ids", []) if norm(x) in row_by_id]
        if len(ids) < 2:
            continue
        keys = {(row_by_id[x]["maintenance date"], row_by_id[x]["maintenance work start"], row_by_id[x]["maintenance work end"]) for x in ids}
        if len(keys) != 1:
            continue
        key = next(iter(keys))
        ai_by_key[key] = g

    for key, ids in candidate_groups.items():
        if len(ids) < 2:
            continue
        date, start, end = key
        g = ai_by_key.get(key, {})
        members = [row_by_id[x] for x in ids]
        departments = []
        equipment = []
        works = []
        dept_hours = {}
        for m in members:
            d = m["maintenance department"] or "Unknown"
            if d not in departments:
                departments.append(d)
            if m["equipment"] and m["equipment"] not in equipment:
                equipment.append(m["equipment"])
            if m["maintenance work"] and m["maintenance work"] not in works:
                works.append(m["maintenance work"])
            dept_hours[d] = round(dept_hours.get(d, 0.0) + m["maintenance_duration_hours"], 2)

        n = len(normalized_groups) + 1
        normalized_groups.append({
            "combined_block_id": f"CB{n:03d}",
            "combined_block_name": str(g.get("combined_block_name") or f"AI Combined Block {n}"),
            "common_location": ", ".join(dict.fromkeys(m["Station Name"] for m in members if m["Station Name"])),
            "common_date": date,
            "shared_window_start": start,
            "shared_window_end": end,
            "combined_work": str(g.get("combined_work") or " | ".join(works)),
            "combined_equipment": str(g.get("combined_equipment") or " | ".join(equipment)),
            "responsible_departments": departments,
            "member_block_ids": ids,
            "department_hours": [{"department": d, "hours": h} for d, h in dept_hours.items()],
            "parallel_departments": g.get("parallel_departments", []) if isinstance(g.get("parallel_departments", []), list) else [],
            "department_timeline": g.get("department_timeline", []) if isinstance(g.get("department_timeline", []), list) else [],
        })
        used.update(ids)

    # Everything not in a multi-record exact date/time group remains single.
    for bid in df["block_id"].astype(str):
        if bid in used:
            continue
        row = row_by_id[bid]
        n = len(normalized_groups) + 1
        normalized_groups.append({
            "combined_block_id": f"CB{n:03d}",
            "combined_block_name": f"Individual Block {bid}",
            "common_location": str(row.get("Station Name", "")),
            "common_date": str(row.get("maintenance date", "")),
            "shared_window_start": str(row.get("maintenance work start", "")),
            "shared_window_end": str(row.get("maintenance work end", "")),
            "combined_work": str(row.get("maintenance work", "")),
            "combined_equipment": str(row.get("equipment", "")),
            "responsible_departments": [str(row.get("maintenance department", ""))],
            "member_block_ids": [bid],
            "department_hours": [{"department": str(row.get("maintenance department", "Unknown")), "hours": round(_row_duration_hours(row), 2)}],
            "parallel_departments": [],
            "department_timeline": [],
        })

    by_id = {}
    for group in normalized_groups:
        for bid in group["member_block_ids"]:
            by_id[bid] = group

    output = {"groups": normalized_groups, "by_id": by_id, "strategy": strategy, "status": ai_status}
    build_ai_combined_blocks._cache = (signature, output)
    return output

def _parse_clock_hour(value):
    """Return decimal hour from HH:MM/HH:MM:SS, or None."""
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "nat", "none"}:
            return None
        parts = text.split(":")
        return float(parts[0]) + float(parts[1]) / 60.0
    except Exception:
        return None


def _clock_duration(start_value, end_value):
    """Return elapsed hours between two clock values, supporting midnight wrap."""
    start = _parse_clock_hour(start_value)
    end = _parse_clock_hour(end_value)
    if start is None or end is None:
        return 0.0
    if end > start:
        return round(end - start, 2)
    if end < start:
        return round((24.0 - start) + end, 2)
    # Equal start/end means a zero-length interval, not a 24-hour block.
    return 0.0


def _row_duration_hours(row):
    # Maintenance duration comes only from explicit maintenance work start/end.
    # Arrival/Departure are train movement times and are never maintenance hours.
    start = _parse_clock_hour(row.get("maintenance work start", ""))
    end = _parse_clock_hour(row.get("maintenance work end", ""))
    if start is not None and end is not None:
        if end > start:
            return round(end - start, 2)
        if end < start:
            return round((24.0 - start) + end, 2)
    try:
        value = float(row.get("maintenance_duration", np.nan))
        if np.isfinite(value) and value > 0:
            return value
    except Exception:
        pass
    return 2.0


def _free_intervals_for_row(row):
    """24-hour maintenance availability excluding the train movement interval."""
    try:
        text = str(row.get("maintenance_free_intervals", ""))
        if text and text.lower() not in {"nan", "none", "[]"}:
            parsed = json.loads(text)
            result = []
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    start, end = float(item[0]), float(item[1])
                    if end > start:
                        result.append((start, end))
            if result:
                return result
    except Exception:
        pass

    # Recalculate only from movement fields if the derived column is absent.
    arr = _parse_clock_hour(row.get("Arrival time", ""))
    dep = _parse_clock_hour(row.get("Departure Time", ""))
    if arr is None or dep is None or arr == dep:
        return [(0.0, 24.0)]
    if dep > arr:
        return [(0.0, arr), (dep, 24.0)]
    return [(dep, arr)]


def _intersect_intervals(interval_sets):
    """Return the common free intervals shared by all members."""
    if not interval_sets:
        return [(0.0, 24.0)]
    current = list(interval_sets[0])
    for intervals in interval_sets[1:]:
        nxt = []
        for a, b in current:
            for c, d in intervals:
                lo, hi = max(a, c), min(b, d)
                if hi > lo:
                    nxt.append((lo, hi))
        current = nxt
        if not current:
            break
    return sorted(current)


def _format_intervals(intervals):
    return "; ".join(
        f"{format_hour(a)}-{format_hour(b)}" for a, b in intervals
    ) if intervals else "No common maintenance window"


def add_combined_block_intelligence(df, combined):
    """Attach block status/details using the CSV's exact maintenance window.

    A combined block is defined only by identical date/start/end. The source
    maintenance interval is the block window. Train Arrival/Departure remain
    train movement times and are never used as maintenance capacity.
    """
    if df.empty:
        return df

    defaults = {
        "combined_window_hours": 0.0,
        "combined_window_start": 0.0,
        "combined_window_end": 24.0,
        "combined_total_work_hours": 0.0,
        "combined_occupied_hours": 0.0,
        "combined_remaining_hours": 0.0,
        "combined_whatif_remaining_hours": 0.0,
        "combined_feasible": True,
        "combined_department_hours": "",
        "combined_department_remaining": "",
        "combined_parallel_departments": "None",
        "combined_timeline": "[]",
        "combined_radar_opportunities": "[]",
        "combined_maintenance_intervals": "",
    }
    for col, default in defaults.items():
        if col not in df.columns:
            df[col] = default

    for group in combined.get("groups", []):
        cbid = str(group.get("combined_block_id", ""))
        ids = [str(x) for x in group.get("member_block_ids", [])]
        members = df[df["block_id"].astype(str).isin(ids)].copy()
        if members.empty:
            continue

        start = _parse_clock_hour(group.get("shared_window_start", ""))
        end = _parse_clock_hour(group.get("shared_window_end", ""))
        # The shared work interval identifies the coordinated work. The
        # possession capacity is a separate fixed 16-hour window.
        window = 16.0

        # Because every member in a group has the same explicit maintenance
        # interval, each department's source workload is the duration of its
        # own member rows. This preserves different work/equipment by department.
        dept_hours = {}
        for _, r in members.iterrows():
            dept = str(r.get("maintenance department", "Unknown")).strip() or "Unknown"
            dept_hours[dept] = dept_hours.get(dept, 0.0) + _row_duration_hours(r)

        # For this timing-based model, departments sharing the exact same
        # maintenance interval are coordinated in parallel. The block occupies
        # the source interval once, not once per department.
        department_text = "; ".join(f"{d}: {h:g}h" for d, h in dept_hours.items())
        remaining = {d: round(max(0.0, window - h), 2) for d, h in dept_hours.items()}
        remaining_text = "; ".join(f"{d}: {h:g}h remaining" for d, h in remaining.items())
        # Different departments can work in parallel. The block therefore
        # occupies the longest department workload, not the sum.
        occupied = round(max(dept_hours.values()) if dept_hours else 0.0, 2)
        total_work = round(sum(dept_hours.values()), 2)

        timeline = []
        for dept, hours in dept_hours.items():
            timeline.append({
                "department": dept,
                "start_offset_hours": 0.0,
                "end_offset_hours": round(min(window, hours), 2),
            })

        interval_text = f"{format_hour(start)}-{format_hour(end)}" if start is not None and end is not None else "Not available"
        mask = df["combined_block_id"].astype(str) == cbid
        df.loc[mask, "combined_window_hours"] = window
        df.loc[mask, "combined_window_start"] = start if start is not None else 0.0
        df.loc[mask, "combined_window_end"] = end if end is not None else 24.0
        df.loc[mask, "combined_total_work_hours"] = total_work
        df.loc[mask, "combined_occupied_hours"] = occupied
        df.loc[mask, "combined_remaining_hours"] = round(max(0.0, window - occupied), 2)
        df.loc[mask, "combined_whatif_remaining_hours"] = round(max(0.0, window - (occupied + 2.0)), 2)
        df.loc[mask, "combined_feasible"] = True
        df.loc[mask, "combined_department_hours"] = department_text
        df.loc[mask, "combined_department_remaining"] = remaining_text
        df.loc[mask, "combined_parallel_departments"] = ", ".join(dept_hours.keys()) if len(dept_hours) > 1 else "None"
        df.loc[mask, "combined_timeline"] = json.dumps(timeline)
        df.loc[mask, "combined_maintenance_intervals"] = interval_text

    return df

def run_ai_block_radar(df):
    """Find future work that can fit into each department's remaining block hours."""
    if df.empty:
        return df

    radar_by_block = {}
    for cbid, members in df.groupby("combined_block_id", sort=False):
        first = members.iloc[0]
        window = float(first.get("combined_window_hours", 16.0) or 16.0)
        remaining_text = str(first.get("combined_department_remaining", ""))
        departments = []
        for _, r in members.iterrows():
            d = str(r.get("maintenance department", "")).strip() or "Unknown"
            if d not in departments:
                departments.append(d)

        tasks = []
        for _, r in members.iterrows():
            tasks.append({
                "Train No": str(r.get("Train No", "")),
                "Train Name": str(r.get("Train Name", "")),
                "Station Code": str(r.get("Station Code", "")),
                "Station Name": str(r.get("Station Name", "")),
                "equipment": str(r.get("equipment", "")),
                "maintenance work": str(r.get("maintenance work", "")),
                "maintenance department": str(r.get("maintenance department", "")),
                "maintenance date": str(r.get("maintenance date", "")),
                "required_hours": float(r.get("maintenance_duration", 2.0)),
            })

        prompt = f"""
You are the RAIL-MIND Opportunity Radar for an already formed maintenance block.
Do not combine trains and do not change existing tasks. Look at each department's
remaining capacity and predict a useful FUTURE maintenance problem that could be
preventively addressed in that department during the remaining hours.

Block maintenance capacity: {window:g} hours
Common maintenance intervals: {str(first.get("combined_maintenance_intervals", ""))}
Department remaining capacity: {remaining_text}
Departments: {departments}

For each department, suggest at most one future problem. It must be related to the
existing station/section, work and equipment, and its estimated duration must fit
that department's remaining hours. Include the exact equipment and estimated work
hours. If nothing sensible fits, return no opportunity for that department.
Train Arrival/Departure are train movement times and must not be used as maintenance time.

CURRENT TASKS:
{json.dumps(tasks, indent=2)}

Return ONLY JSON:
{{"opportunities":[{{"department":"Engineering","future_problem":"...","recommended_work":"...","equipment":"...","estimated_hours":2,"remaining_hours_after":2,"fits":true}}]}}
"""
        try:
            result = ollama_generate(prompt, temperature=0.1)
            raw = result.get("opportunities", [])
            if not isinstance(raw, list):
                raw = []
        except Exception:
            # Reliable fallback: Radar still performs useful preventive work
            # when the local Llama service is unavailable. It uses ONLY the
            # unused 16-hour possession capacity, never train travel hours.
            raw = []
            fallback_equipment = {
                "engineering": "Track inspection trolley + measurement tools",
                "traction": "OHE inspection kit + electrical test equipment",
                "signal and telecommunication": "Signal tester + communication test kit",
            }
            fallback_work = {
                "engineering": ("Early rail/track condition deterioration", "Preventive track inspection and measurement"),
                "traction": ("OHE component wear or tension deviation", "Preventive OHE inspection and electrical checks"),
                "signal and telecommunication": ("Signal/telecommunication component degradation", "Preventive signal and communication testing"),
            }
            for dep in departments:
                key = str(dep).strip().casefold().replace("&", "and")
                remaining = max(0.0, window - sum(
                    float(r.get("maintenance_duration", 2.0) or 2.0)
                    for _, r in members.iterrows()
                    if str(r.get("maintenance department", "")).strip().casefold().replace("&", "and") == key
                ))
                if remaining > 0:
                    dep_key = "signal and telecommunication" if "signal" in key else ("engineering" if "engineering" in key else "traction")
                    work_item = fallback_work[dep_key]
                    raw.append({
                        "department": dep,
                        "future_problem": work_item[0],
                        "recommended_work": work_item[1],
                        "equipment": fallback_equipment[dep_key],
                        "estimated_hours": min(2.0, remaining),
                    })

        clean = []
        # Parse the department capacities from the actual numeric dataframe data.
        dept_capacity = {}
        for _, r in members.iterrows():
            d = str(r.get("maintenance department", "")).strip() or "Unknown"
            h = float(r.get("maintenance_duration", 2.0) or 2.0)
            dept_capacity[d] = dept_capacity.get(d, 0.0) + h
        for o in raw:
            if not isinstance(o, dict):
                continue
            dept = str(o.get("department", "")).strip()
            if dept not in dept_capacity:
                continue
            try:
                hours = float(o.get("estimated_hours", 0))
            except Exception:
                continue
            remaining = max(0.0, window - dept_capacity[dept])
            if hours <= 0 or hours > remaining + 1e-9:
                continue
            clean.append({
                "department": dept,
                "future_problem": str(o.get("future_problem", "")).strip(),
                "recommended_work": str(o.get("recommended_work", "")).strip(),
                "equipment": str(o.get("equipment", "")).strip(),
                "estimated_hours": round(hours, 2),
                "remaining_hours_after": round(remaining - hours, 2),
                "fits": True,
            })
        radar_by_block[str(cbid)] = clean

    df["combined_radar_opportunities"] = df["combined_block_id"].map(
        lambda x: json.dumps(radar_by_block.get(str(x), []))
    )
    df["opportunity"] = df.apply(
        lambda r: "; ".join(
            f"{o['department']}: {o['recommended_work']} | {o['equipment']} | {o['estimated_hours']:g}h"
            for o in json.loads(str(r.get("combined_radar_opportunities", "[]")))
            if isinstance(o, dict) and o.get("fits")
        ) or str(r.get("opportunity", "No suitable remaining-capacity opportunity")),
        axis=1,
    )
    return df

# ============================================================
# APPLY AI DECISIONS
# ============================================================


def apply_ai_decisions(df, user_request=None):
    fleet = run_fleet_ai_planner(df, user_request=user_request)

    decisions = fleet["decisions"]

    # Keep the row-level AI call as a backup/validation layer.
    output = []

    for _, row in df.iterrows():
        bid = str(row["block_id"])
        decision = decisions.get(bid)

        if decision is None:
            decision = normalize_ai_decision(
                call_ollama_for_block(row), row
            )

        # User-submitted requests must receive work that matches the
        # department that raised the request. This prevents a generic AI
        # recommendation from assigning track work/equipment to traction or S&T.
        source_department = str(row.get("department", "")).strip()
        is_user_request = str(row.get("is_user_request", "")).lower() in {"true", "1", "yes"}
        if is_user_request and source_department:
            action, equipment, responsible_department = department_specific_plan(
                source_department, row.get("problem_description", row.get("notes", "")),
                row.get("defect_severity", ""),
            )
            decision["recommended_action"] = action
            decision["equipment"] = equipment
            decision["department"] = responsible_department
            decision["location"] = str(row.get("section", decision.get("location", "")))

        output.append(decision)

    df["ai_risk"] = [x["ai_risk_score"] for x in output]
    df["ai_priority_score"] = [x["ai_priority_score"] for x in output]
    df["opportunity"] = [x["opportunity"] for x in output]
    df["recommended_action"] = [x["recommended_action"] for x in output]
    df["equipment"] = [x["equipment"] for x in output]
    df["department"] = [x["department"] for x in output]
    df["maintenance_location"] = [x["location"] for x in output]
    df["ai_preferred_day"] = [x["preferred_day"] for x in output]
    df["ai_preferred_start"] = [x["preferred_start_hour"] for x in output]
    df["priority"] = [x["priority"] for x in output]
    df["operational_impact"] = [x["operational_impact"] for x in output]
    df["ai_reason"] = [x["reason"] for x in output]
    df["ai_status"] = [x["ai_status"] for x in output]
    df["fleet_ai_strategy"] = fleet["fleet_strategy"]
    df["user_request_status"] = (
        "User request supplied to Llama 3.2 AI"
        if user_request
        else "No additional user request supplied"
    )

    # Hybrid risk: ML remains the numerical predictive model while the
    # generative AI contributes an independent asset/operational assessment.
    # The original CSV risk_score is also preserved as a safety floor.
    # This prevents a genuinely HIGH/CRITICAL block in the supplied railway
    # data from being downgraded to MEDIUM/LOW by model averaging.
    hybrid_risk = (
        df["ml_risk"] * 0.55
        + df["ai_risk"] * 0.45
    )

    observed_risk = pd.to_numeric(
        df["risk_score"], errors="coerce"
    ).fillna(0).clip(0, 100)

    df["predictedrisk"] = (
        pd.concat(
            [hybrid_risk.rename("hybrid"), observed_risk.rename("observed")],
            axis=1,
        ).max(axis=1)
    ).round(1)

    return df


# ============================================================
# OPPORTUNITY OPTIMIZER SCORE
# ============================================================


def calculate_optimizer_score(df):
    risk_component = df["predictedrisk"] / 100.0
    ai_component = df["ai_priority_score"] / 100.0

    duration = df["maintenance_duration"].clip(lower=1)
    window = df["available_window"].clip(lower=1)

    fit = (window - duration).clip(lower=0) / window
    efficiency = (1.0 / duration).clip(upper=1.0)

    # Stronger AI priority influence than the previous rule-only score.
    df["score"] = (
        risk_component * 0.40
        + ai_component * 0.40
        + fit * 0.12
        + efficiency * 0.08
    ).round(3)

    return df


# ============================================================
# OR-TOOLS AUTOMATIC BLOCK PLANNING
# ============================================================


def optimize_maintenance_plan(df):
    """
    Schedule all feasible tasks over a 7-day / 168-hour planning horizon.
    No two maintenance blocks overlap in the demo shared planning resource.
    The objective keeps high-priority work early and stays close to the
    generative AI preferred timing.
    """

    df["planned_day"] = -1
    df["planned_start_hour"] = np.nan
    df["planned_end_hour"] = np.nan
    df["planned_duration"] = df["maintenance_duration"].astype(float)
    df["planning_status"] = "Awaiting Optimization"

    if len(df) == 0:
        return df

    feasible_indices = []

    for i, row in df.iterrows():
        duration = float(row["maintenance_duration"])
        window = float(row["available_window"])

        if duration <= window and duration <= 24:
            feasible_indices.append(i)
        else:
            df.loc[i, "planning_status"] = (
                "CONFLICT - Task exceeds available window"
            )

    if not feasible_indices:
        return df

    # --------------------------------------------------------
    # OR-TOOLS CP-SAT
    # --------------------------------------------------------
    if ORTOOLS_AVAILABLE:
        model = cp_model.CpModel()
        horizon = 7 * 24

        intervals = []
        start_vars = {}
        day_vars = {}
        hour_vars = {}
        deviation_vars = {}

        for i in feasible_indices:
            row = df.loc[i]
            duration = int(np.ceil(float(row["maintenance_duration"])))

            day = model.NewIntVar(
                0,
                6,
                f"day_{i}",
            )

            hour = model.NewIntVar(
                0,
                24 - duration,
                f"hour_{i}",
            )

            absolute_start = model.NewIntVar(
                0,
                horizon - duration,
                f"absolute_start_{i}",
            )

            model.Add(
                absolute_start == day * 24 + hour
            )

            # The train movement interval is unavailable for maintenance.
            # The maintenance interval must fit wholly inside one free
            # maintenance interval of the station/day.
            free_intervals = _free_intervals_for_row(row)
            free_bools = []
            for k, (free_start, free_end) in enumerate(free_intervals):
                free_start_hour = int(np.ceil(free_start - 1e-9))
                free_end_hour = int(np.floor(free_end + 1e-9))
                if free_end_hour - free_start_hour >= duration:
                    allowed = model.NewBoolVar(f"free_{i}_{k}")
                    free_bools.append(allowed)
                    model.Add(absolute_start >= day * 24 + free_start_hour).OnlyEnforceIf(allowed)
                    model.Add(absolute_start + duration <= day * 24 + free_end_hour).OnlyEnforceIf(allowed)
            if free_bools:
                model.AddBoolOr(free_bools)
            else:
                # No whole-hour free interval can hold this task.
                model.Add(absolute_start == horizon)

            interval = model.NewIntervalVar(
                absolute_start,
                duration,
                absolute_start + duration,
                f"maintenance_{i}",
            )

            preferred_day = int(
                np.clip(
                    float(row["ai_preferred_day"]),
                    0,
                    6,
                )
            )

            preferred_hour = int(
                np.clip(
                    round(float(row["ai_preferred_start"])),
                    0,
                    24 - duration,
                )
            )

            preferred_absolute = (
                preferred_day * 24 + preferred_hour
            )

            deviation = model.NewIntVar(
                0,
                horizon,
                f"deviation_{i}",
            )

            model.AddAbsEquality(
                deviation,
                absolute_start - preferred_absolute,
            )

            intervals.append(interval)
            start_vars[i] = absolute_start
            day_vars[i] = day
            hour_vars[i] = hour
            deviation_vars[i] = deviation

        model.AddNoOverlap(intervals)

        # High-priority tasks receive an earlier day. The optimizer also
        # tries to stay close to the time suggested by Llama 3.2.
        deviation_penalty = sum(
            deviation_vars[i]
            * int(20 + float(df.loc[i, "ai_priority_score"]) / 5)
            for i in feasible_indices
        )

        day_penalty = sum(
            day_vars[i]
            * int(80
                  + float(df.loc[i, "ai_priority_score"]) * 8
                  + float(df.loc[i, "predictedrisk"]) * 2)
            for i in feasible_indices
        )

        model.Maximize(
            -deviation_penalty
            -day_penalty
        )

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 8
        solver.parameters.num_search_workers = 8

        status = solver.Solve(model)

        if status in (
            cp_model.OPTIMAL,
            cp_model.FEASIBLE,
        ):
            for i in feasible_indices:
                absolute_start = solver.Value(start_vars[i])
                day = solver.Value(day_vars[i])
                hour = solver.Value(hour_vars[i])
                duration = float(df.loc[i, "maintenance_duration"])

                df.loc[i, "planned_day"] = day
                df.loc[i, "planned_start_hour"] = hour
                df.loc[i, "planned_end_hour"] = hour + duration
                df.loc[i, "planning_status"] = "AI + OR-Tools Optimized"

            return df

    # --------------------------------------------------------
    # Greedy fallback when OR-Tools is not installed.
    # --------------------------------------------------------
    ordered = sorted(
        feasible_indices,
        key=lambda i: (
            -float(df.loc[i, "ai_priority_score"]),
            -float(df.loc[i, "predictedrisk"]),
        ),
    )

    cursor = 0.0

    for i in ordered:
        duration = float(df.loc[i, "maintenance_duration"])

        day = int(cursor // 24)
        hour = cursor % 24

        # Find the first whole-hour free interval that can hold this task.
        placed = False
        while day <= 6 and not placed:
            free_intervals = _free_intervals_for_row(df.loc[i])
            for free_start, free_end in free_intervals:
                candidate = max(hour, float(free_start)) if day == int(cursor // 24) else float(free_start)
                candidate = float(np.ceil(candidate - 1e-9))
                if candidate + duration <= free_end + 1e-9:
                    hour = candidate
                    placed = True
                    break
            if not placed:
                day += 1
                hour = 0.0
                cursor = day * 24.0

        if day > 6 or not placed:
            df.loc[i, "planning_status"] = "Deferred - no safe maintenance window"
            continue

        df.loc[i, "planned_day"] = day
        df.loc[i, "planned_start_hour"] = hour
        df.loc[i, "planned_end_hour"] = hour + duration
        df.loc[i, "planning_status"] = (
            "AI Priority Schedule - OR-Tools unavailable"
        )

        cursor = day * 24 + hour + duration

    return df


# ============================================================
# TIME FORMATTING
# ============================================================


def format_hour(value):
    """Safely format a planning hour, including missing/NaN values."""
    try:
        value = float(value)
        if not np.isfinite(value):
            return "Unscheduled"
    except (TypeError, ValueError):
        return "Unscheduled"

    total_minutes = int(round(value * 60))
    total_minutes %= 24 * 60

    hours = total_minutes // 60
    minutes = total_minutes % 60

    return f"{hours:02d}:{minutes:02d}"


def format_planned_day(day):
    try:
        day = float(day)
        if not np.isfinite(day):
            return "Unscheduled"
        day = int(day)
    except (TypeError, ValueError):
        return "Unscheduled"

    labels = [
        "DAY 1",
        "DAY 2",
        "DAY 3",
        "DAY 4",
        "DAY 5",
        "DAY 6",
        "DAY 7",
    ]

    return labels[day] if 0 <= day < len(labels) else "Unscheduled"


def add_schedule_text(df):
    df["optimized_start"] = df["planned_start_hour"].apply(format_hour)
    df["optimized_end"] = df["planned_end_hour"].apply(format_hour)
    df["planned_day_label"] = df["planned_day"].apply(format_planned_day)

    df["recommended_start"] = df["optimized_start"]
    df["recommended_end"] = df["optimized_end"]

    df["automatic_block_plan"] = df.apply(
        lambda r: (
            f"{r['planned_day_label']} | {r['optimized_start']} - "
            f"{r['optimized_end']} | {r['block_id']} | "
            f"{r['recommended_action']} | Equipment: {r['equipment']} | "
            f"Location: {r['maintenance_location']}"
        ),
        axis=1,
    )

    return df


# ============================================================
# CONFLICT / WHAT-IF
# ============================================================


def detect_conflicts(df):
    df["conflict"] = (
        df["maintenance_duration"]
        > df["available_window"]
    )
    return df


def detect_plan_conflicts(df):
    """Detect overlapping optimized intervals as a safety validation."""

    df["plan_conflict"] = False

    scheduled = []

    for i, row in df.iterrows():
        start = row["planned_start_hour"]
        day = row["planned_day"]
        end = row["planned_end_hour"]

        if pd.isna(start) or pd.isna(day) or pd.isna(end):
            continue

        absolute_start = float(day) * 24 + float(start)
        absolute_end = float(day) * 24 + float(end)

        for other_start, other_end, other_i in scheduled:
            if (
                absolute_start < other_end
                and absolute_end > other_start
            ):
                df.loc[i, "plan_conflict"] = True
                df.loc[other_i, "plan_conflict"] = True

        scheduled.append(
            (absolute_start, absolute_end, i)
        )

    df["conflict"] = (
        df["conflict"] | df["plan_conflict"]
    )

    return df


def what_if_analysis(df):
    df["whatif_remaining"] = (
        df["available_window"]
        - (df["maintenance_duration"] + 2)
    ).round(1)

    def result(value):
        if value < 0:
            return "CONFLICT - AI plan no longer fits"
        if value == 0:
            return "EXACT FIT - No remaining buffer"
        if value <= 1:
            return "TIGHT FIT - Very small time buffer"
        return "FEASIBLE - Maintenance still fits"

    df["whatif_result"] = df["whatif_remaining"].apply(result)
    return df


# ============================================================
# WEEKLY / MONTHLY PLANNING
# ============================================================


def create_maintenance_calendar(df):
    due_days = []
    due_text = []
    periods = []
    weekly = []
    monthly = []

    for _, row in df.iterrows():
        days = calculate_due_days(
            float(row["predictedrisk"])
        )

        period = maintenance_period(days)

        if days == 0:
            text = "Today"
        elif days == 1:
            text = "Tomorrow"
        else:
            text = f"In {days} days"

        due_days.append(days)
        due_text.append(text)
        periods.append(period)

        plan = (
            f"{row['planned_day_label']} | "
            f"{row['optimized_start']}-{row['optimized_end']} | "
            f"{row['block_id']} | {row['recommended_action']} | "
            f"Equipment: {row['equipment']} | "
            f"Location: {row['maintenance_location']}"
        )

        weekly.append(
            plan if days <= 7 else "Not due this week"
        )

        monthly.append(
            plan if days <= 30 else "Not due this month"
        )

    df["due_days"] = due_days
    df["maintenance_due"] = due_text
    df["maintenance_period"] = periods
    df["weekly_plan"] = weekly
    df["monthly_plan"] = monthly

    return df


# ============================================================
# FINAL HUMAN DECISION FIELDS
# ============================================================


def add_human_decision_options(df):
    df["approve_option"] = "Approve as Planned"
    df["adjust_option"] = "Approve with Adjustment"
    df["defer_option"] = "Defer & Monitor"
    df["reject_option"] = "Reject Recommendation"

    df["decision_options"] = (
        "Approve as Planned | "
        "Approve with Adjustment | "
        "Defer & Monitor | "
        "Reject Recommendation"
    )

    df["human_decision"] = "Pending Human Approval"
    df["final_decision"] = "Pending Human Approval"

    return df


# ============================================================
# EXPLANATION / FINAL AI PLAN
# ============================================================


def create_final_ai_plan(df):
    df["final_ai_plan"] = df.apply(
        lambda r: (
            f"AI priority {float(r['ai_priority_score']):.1f}/100. "
            f"{r['recommended_action']}. "
            f"Equipment: {r['equipment']}. "
            f"Department: {r['department']}. "
            f"Location: {r['maintenance_location']}. "
            f"Optimized time: {r['planned_day_label']} "
            f"{r['optimized_start']} - {r['optimized_end']}. "
            f"Priority: {r['priority']}."
        ),
        axis=1,
    )

    return df


def create_explanation(df):
    df["explanation"] = df.apply(
        lambda r: (
            f"RAIL-MIND combines the Random Forest ML risk of "
            f"{get_risk_level(float(r['ml_risk']))} with the Llama 3.2 AI risk assessment "
            f"classified as {get_risk_level(float(r['ai_risk']))}, producing a hybrid risk "
            f"level of {get_risk_level(float(r['predictedrisk']))}. The AI selected "
            f"{r['recommended_action'].lower()} using {r['equipment']} "
            f"at {r['maintenance_location']}. The OR-Tools planner scheduled "
            f"the task for {r['planned_day_label']} from "
            f"{r['optimized_start']} to {r['optimized_end']} while avoiding "
            f"overlap with the other planned maintenance tasks. "
            f"AI reasoning: {r['ai_reason']}"
        ),
        axis=1,
    )

    return df


# ============================================================
# MAIN ENTRY POINT USED BY app.py
# ============================================================


def persist_request_to_csv(request):
    """Persist the latest user information into the SAME cleandata.csv.

    Existing block ID -> update that row.
    New block ID -> append exactly one new row.

    This is deliberately not a separate request database. The CSV remains the
    single source of the planning fleet.
    """
    request = request or {}
    block_id = str(request.get("block_id", "")).strip()
    if not block_id:
        return False, "No block ID supplied"

    raw = pd.read_csv(DATA_PATH)
    if "input_order" not in raw.columns:
        raw["input_order"] = range(len(raw))
    else:
        raw["input_order"] = pd.to_numeric(
            raw["input_order"], errors="coerce"
        )
        raw["input_order"] = raw["input_order"].fillna(
            pd.Series(range(len(raw)), index=raw.index)
        ).astype(int)

    # These columns store the additional information collected by the four
    # steps. They are harmless to the Random Forest because FEATURE_COLUMNS
    # still selects only the original numerical model inputs.
    extra_columns = {
        "signal_rate": np.nan,
        "observed_risk": np.nan,
        "equipment_category": "",
        "available_equipment": "",
        "department": "",
        "preferred_day": 0,
        "preferred_start_hour": 0.0,
        "problem_description": "",
        "requested_by": "",
        "is_user_request": False,
    }
    for column, default in extra_columns.items():
        if column not in raw.columns:
            raw[column] = default

    ids = raw["block_id"].astype(str).str.strip().str.upper()
    matches = raw.index[ids == block_id.upper()].tolist()

    def put(row_index):
        if request.get("section") not in (None, ""):
            raw.loc[row_index, "section"] = str(request["section"])
        if request.get("train_traffic") not in (None, ""):
            raw.loc[row_index, "train_traffic"] = int(request["train_traffic"])
        if request.get("maintenance_duration") not in (None, ""):
            raw.loc[row_index, "maintenance_duration"] = float(request["maintenance_duration"])
        if request.get("available_window") not in (None, ""):
            raw.loc[row_index, "available_window"] = float(request["available_window"])

        # For an existing block, keep the original CSV risk label unless the
        # user explicitly supplied an observed risk.
        observed = float(request.get("observed_risk", 0.0) or 0.0)
        if observed > 0:
            raw.loc[row_index, "risk_score"] = observed

        raw.loc[row_index, "signal_rate"] = float(request.get("signal_rate", 0.0) or 0.0)
        raw.loc[row_index, "observed_risk"] = observed
        raw.loc[row_index, "equipment_category"] = str(request.get("equipment_category", "No preference"))
        raw.loc[row_index, "available_equipment"] = str(request.get("available_equipment", ""))
        raw.loc[row_index, "department"] = str(request.get("department", ""))
        raw.loc[row_index, "preferred_day"] = int(request.get("preferred_day", 0) or 0)
        raw.loc[row_index, "preferred_start_hour"] = float(request.get("preferred_start_hour", 0.0) or 0.0)
        raw.loc[row_index, "problem_description"] = str(request.get("notes", ""))
        raw.loc[row_index, "requested_by"] = str(request.get("requested_by", ""))
        raw.loc[row_index, "is_user_request"] = True

    if matches:
        idx = matches[0]
        put(idx)
        raw.to_csv(DATA_PATH, index=False)
        return False, f"Updated existing block {block_id}"

    # New block: append one row after the existing fleet.
    next_order = int(raw["input_order"].max()) + 1 if len(raw) else 0
    observed = float(request.get("observed_risk", 0.0) or 0.0)
    new_row = {column: default for column, default in extra_columns.items()}
    new_row.update({
        "block_id": block_id,
        "section": str(request.get("section", "New maintenance section")),
        "track_condition": int(request.get("track_condition", 2) or 2),
        "defect_severity": int(request.get("defect_severity", 2) or 2),
        "train_traffic": int(request.get("train_traffic", 100) or 100),
        "maintenance_duration": float(request.get("maintenance_duration", 2.0) or 2.0),
        "available_window": float(request.get("available_window", 4.0) or 4.0),
        "risk_score": observed,
        "signal_rate": float(request.get("signal_rate", 0.0) or 0.0),
        "observed_risk": observed,
        "equipment_category": str(request.get("equipment_category", "No preference")),
        "available_equipment": str(request.get("available_equipment", "")),
        "department": str(request.get("department", "")),
        "preferred_day": int(request.get("preferred_day", 0) or 0),
        "preferred_start_hour": float(request.get("preferred_start_hour", 0.0) or 0.0),
        "problem_description": str(request.get("notes", "")),
        "requested_by": str(request.get("requested_by", "")),
        "is_user_request": True,
        "input_order": next_order,
    })

    raw = pd.concat([raw, pd.DataFrame([new_row])], ignore_index=True)
    raw.to_csv(DATA_PATH, index=False)
    return True, f"Added new block {block_id} as fleet row {len(raw)}"



def persist_department_request(request):
    """Append a department's complete 21-column request to cleandata.csv.

    The submitted request starts in PENDING status. Administration later
    changes that status to APPROVED or REJECTED (or leaves it PENDING when
    deferred). No separate request database is used.
    """
    request = request or {}

    source_columns = [
        "Train No", "Train Name", "SEQ", "Station Code", "Station Name",
        "Arrival time", "Departure Time", "Distance", "Source Station",
        "Source Station Name", "Destination Station", "Destination Station Name",
        "equipment", "maintenance work", "maintenance department",
        "traffic signal", "severity", "maintenance date",
        "maintenance work start", "maintenance work end", "maintenance window",
    ]

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)

    # Keep the user's existing 21 source columns intact. Add the final
    # maintenance-window column if an older copy is missing it.
    for column in source_columns:
        if column not in raw.columns:
            raw[column] = ""

    workflow_defaults = {
        "request_id": "",
        "request_status": "",
        "requested_by": "",
        "request_submitted_at": "",
        "admin_decision": "",
        "admin_decision_at": "",
        "is_user_request": False,
    }
    for column, default in workflow_defaults.items():
        if column not in raw.columns:
            raw[column] = default

    request_id = str(request.get("request_id", "")).strip()
    if not request_id:
        import uuid
        request_id = "REQ-" + uuid.uuid4().hex[:10].upper()

    now = str(request.get("request_submitted_at", "")).strip()
    if not now:
        from datetime import datetime
        now = datetime.now().strftime("%d-%b-%y %H:%M:%S")

    new_row = {column: "" for column in raw.columns}
    for column in source_columns:
        new_row[column] = str(request.get(column, "")).strip()
    new_row["maintenance window"] = "16"

    new_row.update({
        "request_id": request_id,
        "request_status": "Pending",
        "requested_by": str(request.get("requested_by", request.get("maintenance department", ""))).strip(),
        "request_submitted_at": now,
        "admin_decision": "",
        "admin_decision_at": "",
        "is_user_request": True,
    })

    raw = pd.concat([raw, pd.DataFrame([new_row])], ignore_index=True)
    raw.to_csv(DATA_PATH, index=False)
    return request_id


def persist_admin_decision(block_id, decision):
    """Persist Administration's decision for a selected train/request.

    Existing Admin portal controls remain unchanged. This helper only writes
    the decision to the same CSV so department portals can see it.
    """
    block_id = str(block_id or "").strip().upper()
    decision = str(decision or "").strip()
    if not block_id or not os.path.exists(DATA_PATH):
        return False

    raw = pd.read_csv(DATA_PATH, dtype=str, keep_default_na=False)
    if "request_status" not in raw.columns:
        raw["request_status"] = ""
    if "admin_decision" not in raw.columns:
        raw["admin_decision"] = ""
    if "admin_decision_at" not in raw.columns:
        raw["admin_decision_at"] = ""
    if "is_user_request" not in raw.columns:
        raw["is_user_request"] = False

    # load_data() numbers rows B001, B002, ... in source order.
    match = re.fullmatch(r"B(\d+)", block_id)
    if not match:
        return False
    row_number = int(match.group(1)) - 1
    if row_number < 0 or row_number >= len(raw):
        return False

    is_request = str(raw.loc[row_number, "is_user_request"]).strip().lower() in {
        "true", "1", "yes"
    }
    request_id = str(raw.loc[row_number, "request_id"]).strip() if "request_id" in raw.columns else ""
    if not is_request and not request_id:
        return False

    if "APPROVE" in decision:
        status = "Approved"
    elif "REJECT" in decision:
        status = "Rejected"
    elif "DEFER" in decision:
        status = "Pending"
    else:
        status = "Pending"

    from datetime import datetime
    raw.loc[row_number, "request_status"] = status
    raw.loc[row_number, "admin_decision"] = decision
    raw.loc[row_number, "admin_decision_at"] = datetime.now().strftime("%d-%b-%y %H:%M:%S")
    raw.to_csv(DATA_PATH, index=False)
    return True


def apply_user_request_to_fleet(data, user_request=None):
    """Merge the latest maintenance input into the existing CSV fleet.

    An existing block is updated in the same cleandata.csv. A new block is
    appended to that same CSV as the next fleet row. The current planning run
    then reads the persisted fleet.
    """
    request = user_request or {}
    block_id = str(request.get("block_id", "")).strip()

    if not block_id:
        return data

    # Persist first so 10 existing rows become 11 only when a genuinely new
    # block ID is entered. Re-running Streamlit will update that same row, not
    # append another duplicate.
    persist_request_to_csv(request)

    # Re-read the persisted fleet so the AI/ML pipeline always uses the same
    # source file that the user sees as the project dataset.
    data = load_data()
    data = data.copy()
    data["is_user_request"] = False

    matches = data.index[
        data["block_id"].astype(str).str.strip().str.upper()
        == block_id.upper()
    ].tolist()

    if matches:
        idx = matches[0]
        data.loc[idx, "is_user_request"] = True

        # New information supplied by the user replaces the corresponding
        # value for this planning run; CSV condition/severity remain available.
        field_map = {
            "section": "section",
            "train_traffic": "train_traffic",
            "maintenance_duration": "maintenance_duration",
            "available_window": "available_window",
        }
        for source, target in field_map.items():
            if source in request and request[source] not in (None, ""):
                data.loc[idx, target] = request[source]

        data.loc[idx, "user_notes"] = str(request.get("notes", ""))
        data.loc[idx, "signal_rate"] = float(request.get("signal_rate", 0.0) or 0.0)
        data.loc[idx, "observed_risk"] = float(request.get("observed_risk", 0.0) or 0.0)
        data.loc[idx, "equipment_category"] = str(request.get("equipment_category", "No preference"))
        data.loc[idx, "available_equipment"] = str(request.get("available_equipment", ""))
        data.loc[idx, "requested_department"] = str(request.get("department", ""))
        data.loc[idx, "preferred_day"] = int(request.get("preferred_day", 0) or 0)
        data.loc[idx, "preferred_start_hour"] = float(request.get("preferred_start_hour", 0.0) or 0.0)
        return data

    # New block: retain the existing dataset schema and add only the values
    # needed for the AI planning run. Condition/severity are neutral defaults
    # until the user supplies more specific evidence in a later update.
    new_row = {
        "block_id": block_id,
        "section": str(request.get("section", "New maintenance section")),
        "track_condition": int(request.get("track_condition", 2) or 2),
        "defect_severity": int(request.get("defect_severity", 2) or 2),
        "train_traffic": int(request.get("train_traffic", 100) or 100),
        "maintenance_duration": float(request.get("maintenance_duration", 2.0) or 2.0),
        "available_window": float(request.get("available_window", 4.0) or 4.0),
        "risk_score": float(request.get("observed_risk", 0.0) or 0.0),
        "is_user_request": True,
        "user_notes": str(request.get("notes", "")),
        "signal_rate": float(request.get("signal_rate", 0.0) or 0.0),
        "observed_risk": float(request.get("observed_risk", 0.0) or 0.0),
        "equipment_category": str(request.get("equipment_category", "No preference")),
        "available_equipment": str(request.get("available_equipment", "")),
        "requested_department": str(request.get("department", "")),
        "preferred_day": int(request.get("preferred_day", 0) or 0),
        "preferred_start_hour": float(request.get("preferred_start_hour", 0.0) or 0.0),
    }

    data = pd.concat([data, pd.DataFrame([new_row])], ignore_index=True)
    return data



def run_maintenance_review(user_request=None):
    """Review the latest four-step maintenance input without creating a new request system.

    The existing CSV fleet remains the source of railway data. This function only
    reviews the latest user-provided update and returns display-ready fields for
    the Maintenance Review section of the existing dashboard.
    """
    request = user_request or {}

    block_id = str(request.get("block_id", "Unknown block"))
    section = str(request.get("section", "Location not supplied"))
    duration = float(request.get("maintenance_duration", 0) or 0)
    window = float(request.get("available_window", 0) or 0)
    traffic = float(request.get("train_traffic", 0) or 0)
    signal_rate = float(request.get("signal_rate", 0) or 0)
    observed_risk = float(request.get("observed_risk", 0) or 0)
    notes = str(request.get("notes", "")).strip()
    equipment_category = str(request.get("equipment_category", "No preference"))
    available_equipment = str(request.get("available_equipment", "")).strip()
    department = str(request.get("department", "Maintenance Engineering"))

    # Keep the review fast and reliable. The full fleet AI decision is still
    # performed later by run_railmind(); this review is only the input check.
    risk_parts = []
    if observed_risk > 0:
        risk_parts.append(observed_risk)
    if traffic > 0:
        risk_parts.append(min(100.0, traffic / 1.5))
    if duration > window and window > 0:
        risk_parts.append(85.0)

    if risk_parts:
        review_risk = float(np.mean(risk_parts))
    else:
        review_risk = 0.0

    if observed_risk >= 80 or duration > window:
        readiness = "HIGH ATTENTION"
    elif observed_risk >= 60:
        readiness = "REVIEW REQUIRED"
    else:
        readiness = "READY FOR AI PLANNING"

    if duration <= 0:
        feasibility = "maintenance duration required"
    elif window <= 0:
        feasibility = "available window required"
    elif duration <= window:
        feasibility = "fits available maintenance window"
    else:
        feasibility = "does not fit current window"

    if notes:
        summary = (
            f"RAIL-MIND received the latest information for {block_id} at {section}. "
            f"The detailed problem description has been added as AI decision context."
        )
    else:
        summary = (
            f"RAIL-MIND received the latest information for {block_id} at {section}."
        )

    attention_items = []
    if duration > window and window > 0:
        attention_items.append("maintenance duration is longer than the available window")
    if observed_risk >= 70:
        attention_items.append("the observed risk is high")
    if traffic >= 120:
        attention_items.append("traffic is high")
    if signal_rate > 0 and signal_rate < 50:
        attention_items.append("the supplied signal/operational rate is low")
    if not notes:
        attention_items.append("a detailed problem description should be supplied")

    attention = "; ".join(attention_items) if attention_items else "No immediate input conflict detected. AI will evaluate the complete fleet."

    equipment_text = available_equipment or equipment_category

    return {
        "readiness": readiness,
        "summary": summary,
        "attention": attention,
        "data_quality": "complete" if notes and section and block_id else "partial",
        "feasibility": feasibility,
        "risk_focus": (
            f"Observed risk level: {get_risk_level(observed_risk)} | "
            f"Traffic: {traffic:g} | Signal/operational rate: {signal_rate:g} | "
            f"Maintenance: {duration:g} hrs | Window: {window:g} hrs"
        ),
        "equipment": equipment_text,
        "department": department,
        "ai_status": "Input accepted — Llama 3.2 will use it in the fleet planning stage",
    }

def run_railmind(user_request=None):
    global LAST_USER_REQUEST

    user_request = user_request or {}
    LAST_USER_REQUEST = dict(user_request)

    data = load_data()

    # First integrate the latest maintenance input into the SAME CSV fleet.
    # A new block is appended as the next fleet row (for example B011 after
    # B001-B010). An existing block is updated in place.
    data = apply_user_request_to_fleet(data, user_request)

    # 1. AI BLOCK FORMATION is the first planning decision. It uses the source
    # CSV train/station/time/work/equipment/department fields before any risk,
    # radar or optimizer stage.
    combined = build_ai_combined_blocks(data, user_request=user_request)
    data["combined_block_id"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["combined_block_id"])
    data["combined_block_name"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["combined_block_name"])
    data["combined_location"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["common_location"])
    data["combined_date"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["common_date"])
    data["combined_work"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["combined_work"])
    data["combined_equipment"] = data["block_id"].map(lambda bid: combined["by_id"][str(bid)]["combined_equipment"])
    data["combined_members"] = data["block_id"].map(lambda bid: ", ".join(combined["by_id"][str(bid)]["member_block_ids"]))
    data["combined_departments"] = data["block_id"].map(lambda bid: ", ".join(combined["by_id"][str(bid)]["responsible_departments"]))
    data["combined_member_count"] = data["block_id"].map(lambda bid: len(combined["by_id"][str(bid)]["member_block_ids"]))
    data["combined_ai_strategy"] = combined["strategy"]
    data["combined_ai_status"] = combined["status"]

    # 2. Block-level capacity and department timeline. This is calculated from
    # the source arrival/departure windows and AI-selected grouping.
    data = add_combined_block_intelligence(data, combined)

    # 3. Train/load the numerical ML model after AI block formation.
    model = load_or_train_model(data)
    data = predict_ml_risk(data, model)

    # 4. Existing AI decision logic continues unchanged after block formation.
    data = apply_ai_decisions(data, user_request=user_request)

    # 5. Human-readable risk classification. The UI exposes words only.
    data["risk_level"] = data.apply(lambda r: _risk_words_from_source(r.get("severity", ""), r.get("train_traffic", 0)), axis=1)

    # 5. Time and feasibility intelligence.
    data = add_time_intelligence(data)
    data = detect_conflicts(data)

    # 6. Existing Opportunity Radar, now using the remaining hours of each
    # department inside the AI-formed block.
    data = run_ai_block_radar(data)

    # 7. Existing AI opportunity prioritization.
    data = calculate_optimizer_score(data)

    # 6. Automatic block planning.
    data = optimize_maintenance_plan(data)
    data = add_schedule_text(data)
    data = detect_plan_conflicts(data)

    # 7. What-if analysis.
    data = what_if_analysis(data)

    # 8. Weekly/monthly plan.
    data = create_maintenance_calendar(data)

    # 9. Human approval layer.
    data = add_human_decision_options(data)

    # 10. Explainable final AI decision.
    data = create_final_ai_plan(data)
    data = create_explanation(data)

    # Highest AI/hybrid priority first.
    return data.sort_values(
        ["ai_priority_score", "predictedrisk"],
        ascending=False,
    ).reset_index(drop=True)


# ============================================================
# DIRECT TEST
# ============================================================

if __name__ == "__main__":
    result = run_railmind()

    print("\nRAIL-MIND AI BLOCK PLAN\n")
    print(
        result[
            [
                "block_id",
                "ml_risk",
                "ai_risk",
                "predictedrisk",
                "risk_level",
                "ai_priority_score",
                "recommended_action",
                "equipment",
                "department",
                "maintenance_location",
                "planned_day_label",
                "optimized_start",
                "optimized_end",
                "planning_status",
                "ai_status",
            ]
        ].to_string(index=False)
    )
