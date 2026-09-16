import streamlit as st
import base64
import sys
import os
import html
import json
import re
import pandas as pd
import numpy as np

try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False


# =========================================================
# PROJECT PATH
# =========================================================

PROJECT_ROOT = os.path.abspath(
    os.path.dirname(__file__)
)

SRC_PATH = os.path.join(
    PROJECT_ROOT,
    "src"
)

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)


# =========================================================
# BACKEND IMPORT
# =========================================================

try:

    from main import run_railmind, load_data, persist_department_request, persist_admin_decision

except Exception as import_error:

    st.error(
        "RAIL-MIND backend could not be loaded."
    )

    st.warning("Please check that the RAIL-MIND backend is available.")

    st.stop()


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="RAIL-MIND",
    page_icon="🚆",
    layout="wide"
)


# =========================================================
# BACKGROUND IMAGE
# =========================================================

BACKGROUND_PATH = os.path.join(
    PROJECT_ROOT,
    "dashboard",
    "railway.jpg"
)

if os.path.exists(BACKGROUND_PATH):

    with open(
        BACKGROUND_PATH,
        "rb"
    ) as image:

        image_data = base64.b64encode(
            image.read()
        ).decode()

    background = (
        f"data:image/jpeg;base64,{image_data}"
    )

else:

    background = ""


# =========================================================
# GLOBAL CSS
# =========================================================

st.markdown(
    f"""
    <style>

    @import url(
    'https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Poppins:wght@400;500;600;700&display=swap'
    );

    .stApp {{
        background: transparent;
        min-height: 100vh;
    }}

    .stApp::before {{
        content: "";
        position: fixed;
        inset: 0;

        background-image:
            linear-gradient(
                rgba(5,18,42,0.70),
                rgba(30,18,55,0.76)
            ),
            url("{background}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;

        filter: blur(3px);

        transform: scale(1.04);

        z-index: -2;
    }}

    .stApp::after {{
        content: "";
        position: fixed;
        inset: 0;

        background:
            radial-gradient(
                circle at 15% 25%,
                rgba(40,150,220,0.20),
                transparent 35%
            ),
            radial-gradient(
                circle at 85% 75%,
                rgba(170,70,180,0.18),
                transparent 35%
            );

        z-index: -1;
    }}

    .block-container {{
        padding-top: 45px;
        padding-bottom: 40px;
        padding-left: 6%;
        padding-right: 6%;
    }}

    /* Dashboard navigation blocks — keeps the existing theme/background. */
    [data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        min-height: 44px;
        margin: 3px 0;
        border-radius: 10px;
        text-align: left;
        padding: 8px 12px;
        font-weight: 600;
    }}

    .sidebar-section-label {{
        font-size: 15px;
        font-weight: 700;
        letter-spacing: 0.5px;
        margin: 4px 0 8px 0;
    }}

    /* =====================================================
       LOGIN
       ===================================================== */

    .left-title {{
        font-family: 'Orbitron', sans-serif;
        font-size: 58px;
        font-weight: 800;
        letter-spacing: 8px;
        color: white;
        text-shadow: 0 5px 25px rgba(0,0,0,0.45);
    }}

    .left-line {{
        width: 620px;
        max-width: 100%;
        height: 3px;
        margin-top: 18px;
        margin-bottom: 30px;

        background:
            linear-gradient(
                90deg,
                white,
                #55d9ff,
                transparent
            );
    }}

    .left-subtitle {{
        font-family: 'Poppins', sans-serif;
        font-size: 23px;
        font-weight: 500;
        letter-spacing: 4px;
        line-height: 1.7;
        color: #e9f2ff;

        text-shadow: 0 3px 15px rgba(0,0,0,0.5);
    }}

    .tagline {{
        margin-top: 105px;

        font-family: 'Poppins', sans-serif;
        font-size: 34px;
        font-weight: 500;
        line-height: 1.5;
        color: white;

        text-shadow: 0 4px 18px rgba(0,0,0,0.55);
    }}

    .blue {{
        color: #55dcff;
        font-weight: 700;
    }}

    .small-text {{
        margin-top: 35px;

        font-family: 'Poppins', sans-serif;
        font-size: 14px;
        letter-spacing: 2px;
        color: #c9d9ef;
    }}

    .login-box {{
        margin-top: 15px;
        padding: 35px;

        border-radius: 25px;

        background:
            rgba(12,25,55,0.72);

        border:
            1px solid rgba(255,255,255,0.22);

        box-shadow:
            0 25px 70px rgba(0,0,0,0.45);

        backdrop-filter: blur(12px);
    }}

    .login-title {{
        font-family: 'Poppins', sans-serif;
        font-size: 30px;
        font-weight: 700;
        color: white;
    }}

    .login-subtitle {{
        font-family: 'Poppins', sans-serif;
        font-size: 14px;
        line-height: 1.6;
        color: #c8d5eb;
        margin-bottom: 20px;
    }}

    /* =====================================================
       HEADINGS
       ===================================================== */

    .dashboard-title {{
        font-family: 'Orbitron', sans-serif;
        color: white;
        font-size: 34px;
        letter-spacing: 3px;
        margin-top: 20px;
    }}

    .section-title {{
        font-family: 'Poppins', sans-serif;
        color: white;
        font-size: 24px;
        font-weight: 700;
        margin-top: 30px;
        margin-bottom: 12px;
    }}

    /* =====================================================
       INFORMATION BOX
       ===================================================== */

    .info-box {{
        background:
            rgba(5,12,27,0.82);

        border:
            1px solid rgba(255,255,255,0.16);

        border-radius: 20px;

        padding: 26px 30px;

        margin: 12px 0 22px 0;

        box-shadow:
            0 15px 40px rgba(0,0,0,0.35);

        font-family: 'Poppins', sans-serif;

        color: #f4f7ff;

        line-height: 1.8;
    }}

    .info-box-title {{
        font-size: 22px;
        font-weight: 700;
        color: white;
        margin-bottom: 16px;
    }}

    .info-box p {{
        font-size: 15px;
        margin: 10px 0;
    }}

    /* =====================================================
       HIGHLIGHT COLORS
       ===================================================== */

    .cyan {{
        color: #55dcff;
        font-weight: 800;
    }}

    .purple {{
        color: #c084fc;
        font-weight: 800;
    }}

    .gold {{
        color: #ffd166;
        font-weight: 800;
    }}

    .green {{
        color: #55e695;
        font-weight: 800;
    }}

    .pink {{
        color: #ff8fab;
        font-weight: 800;
    }}

    .white-bold {{
        color: white;
        font-weight: 800;
    }}

    /* =====================================================
       RISK BOX
       ===================================================== */

    .risk-box {{
        border-radius: 20px;

        padding: 25px 30px;

        margin: 15px 0 25px 0;

        background:
            rgba(5,12,27,0.86);

        font-family: 'Poppins', sans-serif;

        box-shadow:
            0 15px 40px rgba(0,0,0,0.35);
    }}

    .risk-critical {{
        border: 2px solid #ff3b30;
        box-shadow:
            0 0 25px rgba(255,59,48,0.28);
    }}

    .risk-high {{
        border: 2px solid #ffb020;
        box-shadow:
            0 0 25px rgba(255,176,32,0.22);
    }}

    .risk-medium {{
        border: 2px solid #42a5f5;
        box-shadow:
            0 0 25px rgba(66,165,245,0.20);
    }}

    .risk-low {{
        border: 2px solid #32c759;
        box-shadow:
            0 0 25px rgba(50,199,89,0.20);
    }}

    .risk-label {{
        font-size: 24px;
        font-weight: 700;
        color: white;
    }}

    .critical-text {{
        color: #ff3b30;
        font-weight: 800;
    }}

    .high-text {{
        color: #ffb020;
        font-weight: 800;
    }}

    .medium-text {{
        color: #42a5f5;
        font-weight: 800;
    }}

    .low-text {{
        color: #32c759;
        font-weight: 800;
    }}

    /* =====================================================
       DISCLAIMER
       ===================================================== */

    .disclaimer {{
        margin-top: 45px;
        padding: 18px 22px;

        border-radius: 15px;

        background:
            rgba(3,12,28,0.60);

        border:
            1px solid rgba(255,255,255,0.16);

        color: #d0dbea;

        font-family: 'Poppins', sans-serif;

        font-size: 12px;

        line-height: 1.7;

        box-shadow:
            0 10px 30px rgba(0,0,0,0.25);
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# SAFE HTML RENDERER
# =========================================================

def render_html(content):
    """
    Render HTML as actual HTML instead of displaying
    <p>, <span>, <div> etc. as text.

    This fixes the exact problem shown in the screenshots.
    """

    if hasattr(st, "html"):

        st.html(content)

    else:

        st.markdown(
            content,
            unsafe_allow_html=True
        )


# =========================================================
# BEFORE / AFTER ANALYSIS HELPERS
# =========================================================

def format_hour(hour):
    """Format a decimal hour as a simple 24-hour clock string."""
    try:
        value = float(hour) % 24
    except (TypeError, ValueError):
        value = 0.0
    hours = int(value)
    minutes = int(round((value - hours) * 60))
    if minutes == 60:
        hours = (hours + 1) % 24
        minutes = 0
    return f"{hours:02d}:{minutes:02d}"


def build_before_after(data):
    """Compare the original manual workload with AI combined-block planning.

    Manual time = every source maintenance task performed separately.
    AI time = one occupied block per exact date/start/end group, with departments
    working in parallel; the occupied time is the longest department workload.
    Asset availability is higher when less maintenance time has been consumed.
    """
    data = data.copy()
    if "input_order" not in data.columns:
        data["input_order"] = range(len(data))
    data["input_order"] = pd.to_numeric(data["input_order"], errors="coerce").fillna(
        pd.Series(range(len(data)), index=data.index)
    ).astype(int)

    baseline = data.sort_values("input_order").reset_index(drop=True).copy()
    baseline["manual_order"] = range(1, len(baseline) + 1)
    cursor = 0.0
    manual_curve = []
    for i, row in baseline.iterrows():
        duration = max(0.0, float(row.get("maintenance_duration", 0) or 0))
        cursor += duration
        baseline.loc[i, "manual_cumulative_hour"] = cursor
        manual_curve.append(cursor)
    manual_span = float(cursor)

    # One AI planning block for every exact date + maintenance work start + end.
    if "combined_block_id" in data.columns:
        block_rows = []
        for cbid, members in data.groupby("combined_block_id", sort=False):
            dept_hours = {}
            for _, r in members.iterrows():
                dept = str(r.get("maintenance department", "Unknown")).strip() or "Unknown"
                hours = max(0.0, float(r.get("maintenance_duration", 0) or 0))
                dept_hours[dept] = dept_hours.get(dept, 0.0) + hours
            occupied = max(dept_hours.values()) if dept_hours else 0.0
            first = members.iloc[0]
            block_rows.append({
                "combined_block_id": str(cbid),
                "occupied_hours": occupied,
                "total_work_hours": sum(dept_hours.values()),
                "train_names": ", ".join(members["Train Name"].astype(str).drop_duplicates()),
                "train_nos": ", ".join(members["Train No"].astype(str).drop_duplicates()),
                "date": str(first.get("maintenance date", "")),
                "start": str(first.get("maintenance work start", "")),
                "end": str(first.get("maintenance work end", "")),
            })
        ai_blocks_df = pd.DataFrame(block_rows)
    else:
        ai_blocks_df = pd.DataFrame()

    if ai_blocks_df.empty:
        ai_blocks_df = pd.DataFrame([{
            "combined_block_id": str(row.get("block_id", "")),
            "occupied_hours": max(0.0, float(row.get("maintenance_duration", 0) or 0)),
            "total_work_hours": max(0.0, float(row.get("maintenance_duration", 0) or 0)),
            "train_names": str(row.get("Train Name", "")),
            "train_nos": str(row.get("Train No", "")),
            "date": str(row.get("maintenance date", "")),
            "start": str(row.get("maintenance work start", "")),
            "end": str(row.get("maintenance work end", "")),
        } for _, row in data.iterrows()])

    ai_blocks_df = ai_blocks_df.sort_values("combined_block_id").reset_index(drop=True)
    ai_blocks_df["AI Cumulative Hours"] = ai_blocks_df["occupied_hours"].cumsum()
    ai_span = float(ai_blocks_df["AI Cumulative Hours"].iloc[-1]) if len(ai_blocks_df) else 0.0
    time_saved = manual_span - ai_span

    # A direct planning-efficiency baseline: the manual plan consumes every
    # source task separately; AI preserves the work but removes duplicated
    # occupied time created by parallel departments.
    manual_total = max(manual_span, 1.0)
    manual_asset_curve = [max(0.0, 100.0 - (x / manual_total) * 100.0) for x in manual_curve]
    ai_asset_curve = [max(0.0, 100.0 - (x / manual_total) * 100.0) for x in ai_blocks_df["AI Cumulative Hours"].tolist()]

    # Pad to a common x-axis so both lines can be plotted together.
    steps = list(range(1, max(len(baseline), len(ai_blocks_df)) + 1))
    chart_rows = []
    for i, step in enumerate(steps):
        chart_rows.append({
            "Planning Step": step,
            "Manual Plan — Cumulative Hours": manual_curve[i] if i < len(manual_curve) else manual_curve[-1] if manual_curve else 0.0,
            "AI Plan — Cumulative Hours": ai_blocks_df["AI Cumulative Hours"].iloc[i] if i < len(ai_blocks_df) else ai_span,
            "Manual Asset Availability Index": manual_asset_curve[i] if i < len(manual_asset_curve) else manual_asset_curve[-1] if manual_asset_curve else 100.0,
            "AI Asset Availability Index": ai_asset_curve[i] if i < len(ai_asset_curve) else ai_asset_curve[-1] if ai_asset_curve else 100.0,
        })
    chart_df = pd.DataFrame(chart_rows)

    after_conflicts = int(pd.to_numeric(data.get("plan_conflict", pd.Series(0, index=data.index)), errors="coerce").fillna(0).sum())
    manual_conflicts = 0
    preferred_slots = []
    for _, row in baseline.iterrows():
        try:
            start = float(row.get("ai_preferred_day", 0) or 0) * 24 + float(row.get("ai_preferred_start", 0) or 0)
        except Exception:
            start = 0.0
        end = start + max(0.0, float(row.get("maintenance_duration", 0) or 0))
        if any(start < b and end > a for a, b in preferred_slots):
            manual_conflicts += 1
        preferred_slots.append((start, end))

    detail_rows = []
    for _, b in ai_blocks_df.iterrows():
        detail_rows.append({
            "AI Block": b["combined_block_id"],
            "Train Name(s)": b["train_names"],
            "Train No(s)": b["train_nos"],
            "Maintenance Date": b["date"],
            "Work Interval": f"{b['start']} - {b['end']}",
            "Manual Work Hours": round(float(b["total_work_hours"]), 2),
            "AI Occupied Hours": round(float(b["occupied_hours"]), 2),
            "Parallel Time Saved": round(float(b["total_work_hours"] - b["occupied_hours"]), 2),
            "Asset Availability After Block": round(max(0.0, 100.0 - float(b["AI Cumulative Hours"]) / manual_total * 100.0), 1),
        })
    detail_df = pd.DataFrame(detail_rows)

    combined_count = int(ai_blocks_df["combined_block_id"].nunique()) if len(ai_blocks_df) else len(data)
    comparison = pd.DataFrame([
        {"Planning Measure": "Total maintenance work", "Before — Manual": f"{manual_span:.1f} h", "After — AI": f"{manual_span:.1f} h", "Change / Improvement": "Same maintenance work retained"},
        {"Planning Measure": "Occupied planning time", "Before — Manual": f"{manual_span:.1f} h", "After — AI": f"{ai_span:.1f} h", "Change / Improvement": f"{time_saved:.1f} h saved"},
        {"Planning Measure": "Maintenance blocks", "Before — Manual": str(len(data)), "After — AI": str(combined_count), "Change / Improvement": f"{max(0, len(data)-combined_count)} blocks removed by parallel coordination"},
        {"Planning Measure": "Asset availability", "Before — Manual": "Lower as time is consumed", "After — AI": "Higher because occupied time is reduced", "Change / Improvement": "Less time used = more asset availability"},
        {"Planning Measure": "Schedule overlap conflicts", "Before — Manual": str(manual_conflicts), "After — AI": str(after_conflicts), "Change / Improvement": f"{max(0, manual_conflicts-after_conflicts)} avoided"},
    ])

    return comparison, chart_df, {
        "manual_span": manual_span,
        "ai_span": ai_span,
        "time_saved": time_saved,
        "manual_conflicts": manual_conflicts,
        "ai_conflicts": after_conflicts,
        "manual_blocks": len(data),
        "ai_blocks": combined_count,
        "detail_df": detail_df,
    }


# =========================================================
# SESSION STATE
# =========================================================

if "app_page" not in st.session_state:
    st.session_state.app_page = "landing"

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = ""

if "selected_role" not in st.session_state:
    st.session_state.selected_role = ""

if "decisions" not in st.session_state:
    st.session_state.decisions = {}

if "department_requests" not in st.session_state:
    st.session_state.department_requests = []


# =========================================================
# PAGE 1 — RAIL-MIND INTRODUCTION
# =========================================================

if st.session_state.app_page == "landing" and not st.session_state.logged_in:

    render_html(
        """
        <div class="left-title" style="text-align:center;margin-top:70px;">
            RAIL-MIND
        </div>
        <div class="left-line" style="margin-left:auto;margin-right:auto;"></div>
        <div class="left-subtitle" style="text-align:center;">
            INTELLIGENT RAILWAY<br>
            MAINTENANCE DECISION SYSTEM
        </div>
        <div class="tagline" style="text-align:center;margin-top:25px;">
            “Smarter <span class="blue">Maintenance</span>,<br>
            Safer <span class="blue">Journeys</span>.”
        </div>
        """
    )

   
    render_html(
        """
        <div class="disclaimer" style="max-width:1050px;margin:0 auto 25px auto;">
            <b>⚠️ SIH DEMO PROJECT DISCLAIMER</b><br><br>
            RAIL-MIND is a Smart India Hackathon demonstration project.
            All information shown is simulated and created only for educational
            and demonstration purposes.
            <br><br>
            This demo does not contain original railway operational data,
            confidential infrastructure data, live train tracking information,
            actual railway maintenance records, or real employee credentials.
        </div>
        """
    )

    if st.button("🚀 GET STARTED", use_container_width=True):
        st.session_state.app_page = "login"
        st.rerun()


# =========================================================
# PAGE 2 — DEPARTMENT LOGIN
# =========================================================

elif st.session_state.app_page == "login" and not st.session_state.logged_in:

    render_html(
        """
        <div class="dashboard-title" style="text-align:center;">
            🔐 RAIL-MIND SECURE ACCESS
        </div>
        <p style="text-align:center;color:#cbd5ff;font-size:18px;">
            Select your department to continue
        </p>
        """
    )

    roles = [
        ("Administration", "👑", ""),
        ("Maintenance Engineering", "🛠️", ""),
        ("Traction", "⚡", ""),
        ("Signal & Telecommunication", "📡", ""),
    ]

    role_cols = st.columns(4)
    for col, (role_name, icon, desc) in zip(role_cols, roles):
        with col:
            render_html(
                f"""
                <div class=\"info-box\" style=\"min-height:120px;text-align:center;\">
                    <div style=\"font-size:34px;\">{icon}</div>
                    <div class=\"info-box-title\" style=\"font-size:16px;\">{role_name}</div>
                    <p style=\"font-size:12px;\">{desc}</p>
                </div>
                """
            )
            if st.button("SELECT", key=f"select_{role_name}", use_container_width=True):
                st.session_state.selected_role = role_name
                st.session_state.app_page = "selected_login"
                st.session_state.pop("department_password", None)
                st.rerun()


# =========================================================
# PAGE 3 — SELECTED DEPARTMENT LOGIN
# =========================================================

elif st.session_state.app_page == "selected_login" and not st.session_state.logged_in:

    selected = st.session_state.selected_role

    role_details = {
        "Administration": ("👑", "Full RAIL-MIND control"),
        "Maintenance Engineering": ("🛠️", "Engineering maintenance requests"),
        "Traction": ("⚡", "Traction maintenance requests"),
        "Signal & Telecommunication": ("📡", "S&T maintenance requests"),
    }

    icon, desc = role_details.get(selected, ("🔐", "Department access"))

    render_html(
        f"""
        <div class=\"dashboard-title\" style=\"text-align:center;\">
            🔐 {selected.upper()} LOGIN
        </div>
        <p style=\"text-align:center;color:#cbd5ff;font-size:17px;\">
            Enter the password for the selected department
        </p>

        <div class=\"login-box\" style=\"max-width:650px;margin:35px auto 20px auto;text-align:center;\">
            <div style=\"font-size:48px;margin-bottom:12px;\">{icon}</div>
            <div class=\"login-title\">{selected}</div>
            <div class=\"login-subtitle\">{desc}</div>
        </div>
        """
    )

    password = st.text_input(
        "🔒 Department Password",
        type="password",
        placeholder="Enter password",
        key="department_password",
    )

    passwords = {
        "Administration": "admin@123",
        "Maintenance Engineering": "e@123",
        "Traction": "t@123",
        "Signal & Telecommunication": "st@123",
    }

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🚆 LOGIN TO RAIL-MIND", use_container_width=True):
            if password == passwords.get(selected):
                st.session_state.logged_in = True
                st.session_state.role = selected
                st.session_state.app_page = "dashboard"
                st.session_state.pop("department_password", None)
                st.rerun()
            else:
                st.error("Incorrect password. Please try again.")

    with c2:
        if st.button("← BACK TO DEPARTMENTS", use_container_width=True):
            st.session_state.selected_role = ""
            st.session_state.pop("department_password", None)
            st.session_state.app_page = "login"
            st.rerun()


# =========================================================
# OLD INLINE LOGIN — DISABLED
# =========================================================

elif False and st.session_state.app_page == "login" and not st.session_state.logged_in:
        selected = st.session_state.selected_role
        st.markdown("---")
        render_html(
            f"""
            <div class=\"login-box\" style=\"max-width:620px;margin:auto;\">
                <div class=\"login-title\">{selected}</div>
                <div class=\"login-subtitle\">Enter the department password to access RAIL-MIND.</div>
            </div>
            """
        )

        password = st.text_input(
            "🔒 Password",
            type="password",
            placeholder="Enter department password",
            key="department_password",
        )

        passwords = {
            "Administration": "admin@123",
            "Maintenance Engineering": "e@123",
            "Traction": "t@123",
            "Signal & Telecommunication": "st@123",
        }

        c1, c2 = st.columns(2)
        with c1:
            if st.button("🚆 LOGIN", use_container_width=True):
                if password == passwords[selected]:
                    st.session_state.logged_in = True
                    st.session_state.role = selected
                    st.session_state.app_page = "dashboard"
                    st.rerun()
                else:
                    st.error("Incorrect password. Please try again.")
        with c2:
            if st.button("← BACK", use_container_width=True):
                st.session_state.selected_role = ""
                st.session_state.app_page = "landing"
                st.rerun()


# =========================================================
# DEPARTMENT PORTAL — NON-ADMIN USERS
# =========================================================
# The three department portals use the same professional left-side workflow:
# Welcome -> New Request -> Request Status -> Existing Maintenance Work.
# The Administration portal below is intentionally left unchanged.
# =========================================================

elif st.session_state.logged_in and st.session_state.role != "Administration":

    role = st.session_state.role

    if "department_portal_section" not in st.session_state:
        st.session_state.department_portal_section = "welcome"

    # -----------------------------------------------------
    # Department sidebar — same visual navigation idea as Admin,
    # but with department-specific information.
    # -----------------------------------------------------
    st.sidebar.markdown("# 🚆 RAIL-MIND")
    st.sidebar.caption(f"{role} maintenance portal")
    st.sidebar.markdown("---")

    portal_items = {
        "🏠 Welcome": "welcome",
        "📥 New Request": "new_request",
        "📋 Request Status": "status",
        "🛠️ Existing Work": "existing",
    }

    st.sidebar.markdown('<div class="sidebar-section-label">DEPARTMENT DASHBOARD</div>', unsafe_allow_html=True)
    for label, key in portal_items.items():
        if st.sidebar.button(
            label,
            key=f"dept_sidebar_{key}",
            use_container_width=True,
            type="primary" if st.session_state.department_portal_section == key else "secondary",
        ):
            st.session_state.department_portal_section = key
            st.rerun()

    if st.sidebar.button("🔒 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.role = ""
        st.session_state.app_page = "landing"
        st.session_state.pop("department_portal_section", None)
        st.rerun()

    portal_section = st.session_state.department_portal_section

    render_html(
        f"""
        <div class="dashboard-title">🚆 RAIL-MIND — {html.escape(role.upper())}</div>
        """
    )

    railway_columns = [
        "Train No", "Train Name", "SEQ", "Station Code", "Station Name",
        "Arrival time", "Departure Time", "Distance", "Source Station",
        "Source Station Name", "Destination Station", "Destination Station Name",
        "equipment", "maintenance work", "maintenance department",
        "traffic signal", "severity", "maintenance date",
        "maintenance work start", "maintenance work end", "maintenance window",
    ]

    def _department_key(value):
        text = str(value or "").strip().casefold()
        text = text.replace("&", "and")
        text = re.sub(r"[^a-z0-9]+", " ", text).strip()
        if text in {"signal and telecommunication", "signal telecommunication", "signal and telecommunications"}:
            return "signal and telecommunication"
        if "engineering" in text:
            return "engineering"
        if text == "traction" or text.startswith("traction "):
            return "traction"
        return text

    def _dept_raw():
        try:
            return load_data()
        except Exception as exc:
            st.error(f"Unable to load maintenance data: {exc}")
            return pd.DataFrame()

    def _dept_rows(frame):
        if frame.empty or "maintenance department" not in frame.columns:
            return frame.iloc[0:0].copy()
        wanted = _department_key(role)
        return frame[frame["maintenance department"].map(_department_key) == wanted].copy()

    def _show_21_columns(frame):
        if frame is None or frame.empty:
            st.info("No maintenance records are available for this department.")
            return
        display = frame.copy()
        for col in railway_columns:
            if col not in display.columns:
                display[col] = ""
        extras = [
            c for c in ["request_id", "request_status", "requested_by", "request_submitted_at", "admin_decision", "admin_decision_at"]
            if c in display.columns
        ]
        st.dataframe(display[railway_columns + extras].astype(str), use_container_width=True, hide_index=True)

    # -----------------------------------------------------
    # 1. WELCOME
    # -----------------------------------------------------
    if portal_section == "welcome":
        render_html(
            f"""
            <div class="section-title">🏠 Welcome</div>
            <div class="info-box">
                <div class="info-box-title">👋 Welcome, {html.escape(role)}</div>
                <p>
                    Welcome to your RAIL-MIND maintenance workspace. Your department's
                    knowledge, experience and coordination are an important part of keeping
                    railway assets safe, reliable and ready for service.
                </p>
                <p>
                    Work together with Engineering, Traction, Signal &amp; Telecommunication
                    and Administration by sharing clear maintenance information and keeping
                    every request up to date.
                </p>
                <p><span class="gold">Thank you for helping the maintenance team plan better and work together.</span></p>
            </div>
            """
        )
        raw = _dept_raw()
        existing = _dept_rows(raw)
        requests = raw[raw.get("requested_by", pd.Series("", index=raw.index)).map(_department_key) == _department_key(role)] if not raw.empty else raw
        c1, c2 = st.columns(2)
        c1.metric("Existing maintenance work", len(existing))
        c2.metric("Requests submitted", len(requests))

    # -----------------------------------------------------
    # 2. NEW REQUEST
    # -----------------------------------------------------
    elif portal_section == "new_request":
        render_html(
            """
            <div class="section-title">📥 New Maintenance Request</div>
            <div class="info-box">
                <div class="info-box-title">Submit the Complete Railway Record</div>
                <p>
                    Enter the same <span class="gold">21 railway fields</span> used in the
                    maintenance dataset. The request is automatically saved to
                    <span class="cyan">cleandata.csv</span> as <span class="gold">Pending</span>
                    and is then available to Administration for approval.
                </p>
            </div>
            """
        )

        with st.form("department_full_21_request_form", clear_on_submit=False):
            st.markdown("#### 🚆 Train & Movement Information")
            c1, c2, c3 = st.columns(3)
            with c1:
                req_train_no = st.text_input("Train No *")
                req_train_name = st.text_input("Train Name *")
                req_seq = st.text_input("SEQ")
                req_station_code = st.text_input("Station Code *")
            with c2:
                req_station_name = st.text_input("Station Name *")
                req_arrival = st.text_input("Arrival time *", placeholder="HH:MM:SS")
                req_departure = st.text_input("Departure Time *", placeholder="HH:MM:SS")
                req_distance = st.text_input("Distance")
            with c3:
                req_source = st.text_input("Source Station")
                req_source_name = st.text_input("Source Station Name")
                req_destination = st.text_input("Destination Station")
                req_destination_name = st.text_input("Destination Station Name")

            st.markdown("#### 🛠️ Maintenance Information")
            c1, c2 = st.columns(2)
            with c1:
                req_equipment = st.text_input("Equipment *")
                req_work = st.text_area("Maintenance work *", height=90)
                st.text_input("Maintenance department", value=role, disabled=True)
                req_traffic = st.text_input("Traffic signal")
            with c2:
                severity_options = [
                    "Low (Routine)",
                    "Medium (Has Time)",
                    "High (As Soon as Possible)",
                    "Critical (Immediately)",
                ]
                req_severity = st.selectbox("Severity *", severity_options)
                req_date = st.text_input("Maintenance date *", placeholder="21-Sep-26")
                req_work_start = st.text_input("Maintenance work start *", placeholder="11:00:00")
                req_work_end = st.text_input("Maintenance work end *", placeholder="13:00:00")
                st.number_input("Maintenance window (hours)", min_value=16.0, max_value=16.0, value=16.0, step=1.0, disabled=True)

            submitted = st.form_submit_button("📤 SUBMIT NEW MAINTENANCE REQUEST", use_container_width=True)

        if submitted:
            required_values = {
                "Train No": req_train_no,
                "Train Name": req_train_name,
                "Station Code": req_station_code,
                "Station Name": req_station_name,
                "Arrival time": req_arrival,
                "Departure Time": req_departure,
                "Equipment": req_equipment,
                "Maintenance work": req_work,
                "Maintenance date": req_date,
                "Maintenance work start": req_work_start,
                "Maintenance work end": req_work_end,
            }
            missing = [name for name, value in required_values.items() if not str(value).strip()]
            if missing:
                st.error("Please complete: " + ", ".join(missing))
            else:
                request_payload = {
                    "Train No": req_train_no.strip(),
                    "Train Name": req_train_name.strip(),
                    "SEQ": req_seq.strip(),
                    "Station Code": req_station_code.strip(),
                    "Station Name": req_station_name.strip(),
                    "Arrival time": req_arrival.strip(),
                    "Departure Time": req_departure.strip(),
                    "Distance": req_distance.strip(),
                    "Source Station": req_source.strip(),
                    "Source Station Name": req_source_name.strip(),
                    "Destination Station": req_destination.strip(),
                    "Destination Station Name": req_destination_name.strip(),
                    "equipment": req_equipment.strip(),
                    "maintenance work": req_work.strip(),
                    "maintenance department": role,
                    "traffic signal": req_traffic.strip(),
                    "severity": req_severity,
                    "maintenance date": req_date.strip(),
                    "maintenance work start": req_work_start.strip(),
                    "maintenance work end": req_work_end.strip(),
                    "maintenance window": "16",
                    "requested_by": role,
                }
                try:
                    request_id = persist_department_request(request_payload)
                    st.success(f"Request {request_id} saved to cleandata.csv. Status: Pending Administration Approval.")
                    st.session_state.department_portal_section = "status"
                    st.rerun()
                except Exception as exc:
                    st.error(f"Request could not be saved to cleandata.csv: {exc}")

    # -----------------------------------------------------
    # 3. REQUEST STATUS
    # -----------------------------------------------------
    elif portal_section == "status":
        render_html(
            """
            <div class="section-title">📋 Request Status</div>
            <div class="info-box">
                <div class="info-box-title">Administration Decision Status</div>
                <p>
                    Your request stays <span class="gold">Pending</span> until Administration
                    reviews it. Once a decision is made, the same status is read back from
                    the CSV so your department always sees the latest decision.
                </p>
            </div>
            """
        )
        raw = _dept_raw()
        if not raw.empty:
            mask = raw.get("is_user_request", pd.Series(False, index=raw.index)).astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            requested_by = raw.get("requested_by", pd.Series("", index=raw.index)).map(_department_key)
            requests = raw[mask & (requested_by == _department_key(role))].copy()
            if requests.empty:
                st.info("No new maintenance requests have been submitted by this department.")
            else:
                for _, request_row in requests.iterrows():
                    status = str(request_row.get("request_status", "Pending") or "Pending").strip() or "Pending"
                    icon = {"Approved":"✅", "Rejected":"❌", "Pending":"⏳"}.get(status, "⏳")
                    request_id = str(request_row.get("request_id", "Request"))
                    render_html(
                        f"""
                        <div class="info-box">
                            <div class="info-box-title">{icon} {html.escape(request_id)} — {html.escape(status)}</div>
                            <p><b>Train:</b> {html.escape(str(request_row.get('Train Name','')))} / {html.escape(str(request_row.get('Train No','')))}</p>
                            <p><b>Work:</b> {html.escape(str(request_row.get('maintenance work','')))} &nbsp; | &nbsp; <b>Department:</b> {html.escape(str(request_row.get('maintenance department','')))}</p>
                            <p><b>Admin decision:</b> {html.escape(str(request_row.get('admin_decision','')) or 'Awaiting Administration')}</p>
                        </div>
                        """
                    )
                    with st.expander(f"View all 21 fields — {request_id}", expanded=False):
                        _show_21_columns(pd.DataFrame([request_row]))

    # -----------------------------------------------------
    # 4. EXISTING MAINTENANCE WORK
    # -----------------------------------------------------
    elif portal_section == "existing":
        render_html(
            f"""
            <div class="section-title">🛠️ Existing Maintenance Work</div>
            <div class="info-box">
                <div class="info-box-title">{html.escape(role)} — Existing Work</div>
                <p>
                    These are the maintenance records already assigned to your department.
                    The full railway record is available so your team can coordinate the
                    <span class="cyan">train, location, work, equipment, timing, traffic and severity</span>.
                    Approved new requests are added to this list automatically.
                </p>
            </div>
            """
        )
        raw = _dept_raw()
        existing = _dept_rows(raw)
        if not existing.empty and "request_status" in existing.columns:
            is_new = existing.get("is_user_request", pd.Series(False, index=existing.index)).astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            status = existing["request_status"].astype(str).str.strip()
            existing = existing[(~is_new) | (status == "Approved")]
        if existing.empty:
            st.info("No maintenance records are available for this department.")
        else:
            # Existing work is shown as individual work cards rather than a
            # spreadsheet table. All source values remain unchanged.
            for idx, work_row in existing.reset_index(drop=True).iterrows():
                train_name = html.escape(str(work_row.get("Train Name", "")))
                train_no = html.escape(str(work_row.get("Train No", "")))
                dept = html.escape(str(work_row.get("maintenance department", "")))
                equipment = html.escape(str(work_row.get("equipment", "")))
                work = html.escape(str(work_row.get("maintenance work", "")))
                date = html.escape(str(work_row.get("maintenance date", "")))
                start = html.escape(str(work_row.get("maintenance work start", "")))
                end = html.escape(str(work_row.get("maintenance work end", "")))
                station = html.escape(str(work_row.get("Station Name", "")))
                station_code = html.escape(str(work_row.get("Station Code", "")))
                severity = html.escape(str(work_row.get("severity", "")))
                window = html.escape(str(work_row.get("maintenance window", "16")))

                render_html(f"""
                    <div class="info-box" style="margin-bottom:16px;">
                        <div class="info-box-title">🚆 {train_name} <span class="cyan">/ {train_no}</span></div>
                        <p><b>📍 Location:</b> {station} ({station_code}) &nbsp; | &nbsp; <b>📅 Date:</b> {date}</p>
                        <p><b>⏱️ Maintenance:</b> {start} – {end} &nbsp; | &nbsp; <b>Possession Window:</b> {window} h</p>
                        <p><b>🛠️ Equipment:</b> {equipment}</p>
                        <p><b>🔧 Work:</b> {work}</p>
                        <p><b>🏢 Department:</b> {dept} &nbsp; | &nbsp; <b>⚠️ Severity:</b> {severity}</p>
                    </div>
                """)

                with st.expander(f"View complete railway record — {train_name} / {train_no}", expanded=False):
                    _show_21_columns(pd.DataFrame([work_row]))


# =========================================================
# DASHBOARD — TRAIN-FIRST NAVIGATION
# =========================================================


# =========================================================

else:
    render_html("""
        <div class="dashboard-title">🚆 RAIL-MIND</div>
        <p style="color:#dce9ff;font-size:17px;">Intelligent Railway Maintenance Decision System</p>
    """)

    # -----------------------------------------------------
    # Sidebar: dashboard-style navigation + train selection
    # -----------------------------------------------------
    # Load the actual uploaded CSV-derived planning result before the sidebar
    # uses it. This fixes the previous NameError where `data` was referenced
    # before it existed.
    if "railmind_data" not in st.session_state:
        st.session_state.railmind_data = run_railmind()
    data = st.session_state.railmind_data.copy()

    st.sidebar.markdown("# 🚆 RAIL-MIND")
    st.sidebar.caption("Train-first maintenance intelligence")
    st.sidebar.markdown("---")

    nav_items = {
        "🏠 Welcome": "welcome",
        "📊 Maintenance Overview": "overview",
        "🛠️ Asset & Risk": "risk",
        "🔗 Combined / Single Block": "combined",
        "🔮 Opportunity Radar": "radar",
        "⚙️ Opportunity Optimizer": "optimizer",
        "⏱️ Time Intelligence": "time",
        "🧪 What-If": "whatif",
        "📈 Before & After": "before_after",
        "👤 Human Decision": "human",
        "📋 Final Decision": "final",
    }

    # Dashboard-style navigation: rectangular clickable blocks instead of
    # radio circles. The existing background/theme is unchanged.
    if "dashboard_navigation" not in st.session_state:
        st.session_state.dashboard_navigation = "welcome"

    # Train selection is finalized through callbacks so Streamlit never tries
    # to mutate a widget's session-state key after that widget is created.
    if "finalized_train_key" not in st.session_state:
        st.session_state.finalized_train_key = ""
    if "finalized_train_name" not in st.session_state:
        st.session_state.finalized_train_name = ""
    if "finalized_train_no" not in st.session_state:
        st.session_state.finalized_train_no = ""
    if "train_selector_version" not in st.session_state:
        st.session_state.train_selector_version = 0

    # IMPORTANT: never write to a selectbox's own session_state key after the
    # widget has been created.  Instead, Finalize copies the selection into
    # separate persistent keys, while Clear changes the widget-key version.
    selector_version = int(st.session_state.get("train_selector_version", 0))
    name_widget_key = f"selected_train_name_{selector_version}"
    no_widget_key = f"selected_train_no_{selector_version}"

    def finalize_selected_train():
        name = st.session_state.get(name_widget_key)
        number = st.session_state.get(no_widget_key)
        if name and number:
            st.session_state.finalized_train_name = str(name)
            st.session_state.finalized_train_no = str(number)
            st.session_state.finalized_train_key = f"{name}|||{number}"

    def clear_selected_train():
        # Do not mutate the active selectbox keys. A new key version creates
        # fresh widgets on the next rerun and avoids Streamlit's widget-state
        # mutation exception.
        st.session_state.train_selector_version = int(st.session_state.get("train_selector_version", 0)) + 1
        st.session_state.finalized_train_key = ""
        st.session_state.finalized_train_name = ""
        st.session_state.finalized_train_no = ""

    st.sidebar.markdown('<div class="sidebar-section-label">DASHBOARD</div>', unsafe_allow_html=True)
    for nav_label, nav_key in nav_items.items():
        is_active = st.session_state.dashboard_navigation == nav_key
        active_class = " sidebar-nav-active" if is_active else ""
        # The button itself is the clickable block; no radio control is used.
        if st.sidebar.button(
            nav_label,
            key=f"nav_{nav_key}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state.dashboard_navigation = nav_key
            st.rerun()

    selected_nav = st.session_state.dashboard_navigation

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🚆 Select Train")
    st.sidebar.caption("Select the Train Name and Train No. All analysis below follows this selection.")

    train_pairs = (
        data[["Train Name", "Train No"]]
        .astype(str)
        .drop_duplicates()
        .sort_values(["Train Name", "Train No"])
    )

    train_names = train_pairs["Train Name"].tolist()
    chosen_train_name = st.sidebar.selectbox(
        "Train Name",
        train_names,
        index=None,
        placeholder="Select Train Name",
        key=name_widget_key,
    )

    if chosen_train_name:
        available_numbers = train_pairs.loc[
            train_pairs["Train Name"] == chosen_train_name, "Train No"
        ].tolist()
    else:
        available_numbers = []

    chosen_train_no = st.sidebar.selectbox(
        "Train No",
        available_numbers,
        index=None,
        placeholder="Select Train No",
        key=no_widget_key,
        disabled=not bool(chosen_train_name),
    )

    # The finalized train is the single global selection for the entire
    # dashboard. Every section below uses this same train automatically; the
    # user never has to select a train again for Radar, Optimizer, Time,
    # What-If, Before/After, Human Decision or Final Decision.
    finalized_name = str(st.session_state.get("finalized_train_name", ""))
    finalized_no = str(st.session_state.get("finalized_train_no", ""))

    selected = None
    selected_rows = pd.DataFrame()
    if finalized_name and finalized_no:
        selected_rows = data[
            (data["Train Name"].astype(str) == finalized_name)
            & (data["Train No"].astype(str) == finalized_no)
        ].copy()
        if not selected_rows.empty:
            selected = selected_rows.iloc[0]
            if (chosen_train_name != finalized_name or str(chosen_train_no) != finalized_no):
                st.sidebar.info(f"Active train: {finalized_name} / {finalized_no}")

    # Show a clear status next to the selector. Changing the selector does not
    # change the active dashboard until Finalize is pressed.
    if chosen_train_name and chosen_train_no:
        pending_key = f"{chosen_train_name}|||{chosen_train_no}"
        if pending_key == st.session_state.get("finalized_train_key", ""):
            st.sidebar.success(f"Finalized: {chosen_train_name} / {chosen_train_no}")
        else:
            st.sidebar.info("New train selected. Click 'Finalize Selected Train' to make it the dashboard train.")

    # Finalize is the explicit confirmation that opens the selected-train
    # analysis pages. It is intentionally separate from Clear Selection.
    st.sidebar.button(
        "✅ Finalize Selected Train",
        use_container_width=True,
        type="primary",
        disabled=not bool(chosen_train_name and chosen_train_no),
        on_click=finalize_selected_train,
    )

    st.sidebar.button(
        "🔄 Clear Train Selection",
        use_container_width=True,
        on_click=clear_selected_train,
    )

    if st.sidebar.button("🔒 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.role = ""
        st.session_state.app_page = "landing"
        st.rerun()

    # -----------------------------------------------------
    # Source CSV columns — NEVER rename or rewrite these.
    # The uploaded file currently contains 18 source columns.
    # -----------------------------------------------------
    SOURCE_COLUMNS = [
        "Train No", "Train Name", "SEQ", "Station Code", "Station Name",
        "Arrival time", "Departure Time", "Distance", "Source Station",
        "Source Station Name", "Destination Station", "Destination Station Name",
        "equipment", "maintenance work", "maintenance department",
        "traffic signal", "severity", "maintenance date",
        "maintenance work start", "maintenance work end", "maintenance window",
    ]

    def esc(value):
        return html.escape(str(value))

    def parse_time(value):
        try:
            parts = str(value).strip().split(":")
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return None

    def duration_from_source(row):
        # Kept only for compatibility with the existing page. It returns the
        # separate maintenance planning duration, never train travel time.
        try:
            return float(row.get("maintenance_duration", 0))
        except (TypeError, ValueError):
            return None

    def source_table(frame):
        cols = [c for c in SOURCE_COLUMNS if c in frame.columns]
        view = frame[cols].copy()
        # Convert to strings for presentation only; source dataframe itself is untouched.
        return view.astype(str)

    def require_train():
        finalized_key = st.session_state.get("finalized_train_key", "")

        if selected is None or not finalized_key:
            render_html("""
                <div class="info-box">
                    <div class="info-box-title">🚆 Select and Finalize Train</div>
                    <p>Please select the <span class="cyan">Train Name</span> and <span class="cyan">Train No</span> from the left dashboard, then click <span class="gold">Finalize Selected Train</span>. The selected train's respective information will open here.</p>
                </div>
            """)
            return False
        return True

    # -----------------------------------------------------
    # WELCOME
    # -----------------------------------------------------
    if selected_nav == "welcome":
        render_html("""
            <div class="section-title">🏠 Welcome</div>
            <div class="info-box">
                <div class="info-box-title">👋 Greetings from RAIL-MIND</div>
                <p>Welcome to a smarter way to plan railway maintenance — coordinated work, better use of time, and clearer decisions.</p>
                <p>Choose one train from the dashboard to explore its complete maintenance journey.</p>
            </div>
            <div class="info-box">
                <div class="info-box-title">✨ Plan smarter. Coordinate better. Decide with confidence.</div>
                <p>Follow the planning order from <span class="cyan">Asset & Risk</span> → <span class="cyan">Combined / Single Block</span> → <span class="cyan">Opportunity Radar</span> → <span class="cyan">Opportunity Optimizer</span> → <span class="cyan">Time Intelligence</span> → <span class="cyan">What-If</span> → <span class="cyan">Before & After</span> → <span class="cyan">Human Decision</span> → <span class="cyan">Final Decision</span>.</p>
            </div>
        """)

    # -----------------------------------------------------
    # MAINTENANCE OVERVIEW
    # -----------------------------------------------------
    elif selected_nav == "overview":
        render_html("""
            <div class="section-title">📊 Maintenance Overview</div>
        """)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Source Records", len(data))
        c2.metric("Train Name / No Pairs", len(train_pairs))
        c3.metric("Maintenance Departments", data["maintenance department"].nunique())
        c4.metric("Maintenance Dates", data["maintenance date"].nunique())
        st.dataframe(source_table(data), use_container_width=True, hide_index=True)

    # -----------------------------------------------------
    # SELECTED-TRAIN PAGES
    # -----------------------------------------------------
    else:
        if not require_train():
            st.stop()

        # The selected train has one source record in the supplied CSV.
        # If a future CSV contains multiple rows for the same train, the page
        # still uses all matching rows for combined-member display.
        row = selected
        block = esc(row.get("block_id", ""))
        risk_level = str(row.get("risk_level", "MEDIUM")).upper()
        if risk_level not in {"CRITICAL", "HIGH", "MEDIUM", "LOW"}:
            risk_level = "MEDIUM"

        risk_class = f"risk-{risk_level.lower()}"
        risk_icon = {"CRITICAL":"🚨", "HIGH":"⚠️", "MEDIUM":"🔵", "LOW":"🟢"}[risk_level]
        risk_message = {
            "CRITICAL":"Immediate human attention is recommended.",
            "HIGH":"High-priority maintenance should be planned.",
            "MEDIUM":"Preventive maintenance should be scheduled.",
            "LOW":"Continue monitoring and routine inspection.",
        }[risk_level]

        maintenance_hours = duration_from_source(row)
        duration_text = f"{maintenance_hours:g} hours" if maintenance_hours is not None else "Not available"
        arr = esc(row.get("Arrival time", ""))
        dep = esc(row.get("Departure Time", ""))
        train_name = esc(row.get("Train Name", ""))
        train_no = esc(row.get("Train No", ""))
        station = esc(row.get("Station Name", ""))
        station_code = esc(row.get("Station Code", ""))
        equipment = esc(row.get("equipment", ""))
        work = esc(row.get("maintenance work", ""))
        dept = esc(row.get("maintenance department", ""))
        date = esc(row.get("maintenance date", ""))
        traffic = esc(row.get("traffic signal", ""))
        severity = esc(row.get("severity", ""))
        opportunity = esc(row.get("opportunity", ""))
        ai_priority = float(row.get("ai_priority_score", 0) or 0)
        optimizer_score = float(row.get("score", 0) or 0)
        remaining = float(row.get("remainingtime", 0) or 0)
        window = float(row.get("available_window", maintenance_hours or 7) or 7)
        time_usage = float(row.get("timeusage", 0) or 0)
        conflict = bool(row.get("conflict", False))
        recommended_action = esc(row.get("recommended_action", work))
        planned_day = esc(row.get("planned_day_label", "Unscheduled"))
        opt_start = esc(row.get("optimized_start", arr))
        opt_end = esc(row.get("optimized_end", dep))

        # A selected train can have more than one source record. Show every
        # block associated with that selected train without asking for another
        # train selection.
        selected_block_ids = set(selected_rows.get("combined_block_id", pd.Series(dtype=str)).astype(str).tolist())
        combined_members = data[data["combined_block_id"].astype(str).isin(selected_block_ids)].copy()
        combined_id = str(row.get("combined_block_id", ""))
        combined_group_members = data[data["combined_block_id"].astype(str) == combined_id].copy()
        linked_group_ids = list(dict.fromkeys(combined_members["combined_block_id"].astype(str).tolist())) if not combined_members.empty else [combined_id]
        linked_group_summary = []
        for gid in linked_group_ids:
            gm = data[data["combined_block_id"].astype(str) == gid].copy()
            if gm.empty:
                continue
            linked_group_summary.append({
                "Block": gid,
                "Status": "Combined" if len(gm) > 1 else "Single",
                "Trains": ", ".join(dict.fromkeys(gm["Train No"].astype(str).tolist())),
                "Departments": ", ".join(dict.fromkeys(gm["maintenance department"].astype(str).tolist())),
                "Equipment": ", ".join(dict.fromkeys(gm["equipment"].astype(str).tolist())),
                "Window (h)": float(gm.iloc[0].get("combined_window_hours", 7) or 7),
            })
        combined_member_count = len(combined_group_members)
        is_combined = combined_member_count > 1
        combined_name = esc(row.get("combined_block_name", ""))
        combined_window = float(row.get("combined_window_hours", 16) or 7)
        combined_remaining = float(row.get("combined_remaining_hours", 0) or 0)
        combined_occupied = float(row.get("combined_occupied_hours", 0) or 0)
        combined_dept_hours = esc(row.get("combined_department_hours", ""))
        combined_dept_remaining = esc(row.get("combined_department_remaining", ""))
        combined_parallel = esc(row.get("combined_parallel_departments", "None"))
        try:
            timeline_items = json.loads(str(row.get("combined_timeline", "[]")))
        except Exception:
            timeline_items = []
        try:
            radar_items = json.loads(str(row.get("combined_radar_opportunities", "[]")))
        except Exception:
            radar_items = []
        department_capacity_rows = []
        for dep_name, dep_group in combined_group_members.groupby("maintenance department", sort=False):
            dep_hours = float(dep_group["maintenance_duration"].astype(float).sum())
            dep_remaining = max(0.0, combined_window - dep_hours)
            department_capacity_rows.append({
                "Department": str(dep_name),
                "Current work (h)": round(dep_hours, 2),
                "Remaining (h)": round(dep_remaining, 2),
                "After +2h (h)": round(dep_remaining - 2.0, 2),
                "What-If": "CONFLICT" if dep_hours + 2.0 > combined_window else "FITS",
            })

        # -------------------------------------------------
        # ASSET & RISK
        # -------------------------------------------------
        if selected_nav == "risk":
            render_html(f"""
                <div class="section-title">🛠️ Asset & Risk</div>
                <div class="info-box">
                    <div class="info-box-title">🚆 Selected Train</div>
                    <p><span class="cyan">Train Name:</span> {train_name} &nbsp; | &nbsp; <span class="cyan">Train No:</span> {train_no}</p>
                    <p><span class="cyan">SEQ:</span> {esc(row.get('SEQ',''))} &nbsp; | &nbsp; <span class="cyan">Station:</span> {station} ({station_code})</p>
                    <p><span class="cyan">Train arrival:</span> {arr} &nbsp; | &nbsp; <span class="cyan">Train departure:</span> {dep} &nbsp; | &nbsp; <span class="gold">Maintenance work duration:</span> {duration_text}</p>
                    <p><span class="gold">Maintenance possession window:</span> {combined_window:g} hours</p>
                    <p><span class="cyan">Equipment:</span> {equipment} &nbsp; | &nbsp; <span class="cyan">Department:</span> {dept}</p>
                    <p><span class="cyan">Maintenance work:</span> {work}</p>
                    <p><span class="cyan">Maintenance date:</span> {date} &nbsp; | &nbsp; <span class="cyan">Traffic signal:</span> {traffic} &nbsp; | &nbsp; <span class="cyan">Severity:</span> {severity}</p>
                </div>
            """)
            render_html(f"""
                <div class="risk-box {risk_class}">
                    <div class="risk-label">{risk_icon} RISK LEVEL: <span>{risk_level}</span></div>
                    <p>{risk_message}</p>
                </div>
            """)

            # Train traffic and severity are shown as operational signals for
            # every train in the selected combined block.
            graph_members = combined_group_members.copy() if not combined_group_members.empty else selected_rows.copy()
            if not graph_members.empty and PLOTLY_AVAILABLE:
                g = graph_members[["Train Name", "Train No", "traffic signal", "severity"]].copy()
                g["Train"] = g["Train Name"].astype(str) + " / " + g["Train No"].astype(str)
                g["Traffic"] = pd.to_numeric(g["traffic signal"], errors="coerce").fillna(0)
                sev_map = {"low":1, "medium":2, "high":3, "critical":4}
                g["Severity Level"] = g["severity"].astype(str).str.lower().map(lambda x: next((v for k,v in sev_map.items() if k in x), 0))
                gc1, gc2 = st.columns(2)
                with gc1:
                    fig_traffic = px.bar(g, x="Train", y="Traffic", title="Train Traffic", labels={"Traffic":"Traffic signal"})
                    fig_traffic.update_layout(height=340, margin=dict(l=20,r=20,t=60,b=70))
                    st.plotly_chart(fig_traffic, use_container_width=True)
                with gc2:
                    fig_severity = px.bar(g, x="Train", y="Severity Level", title="Traffic Severity", labels={"Severity Level":"Severity (1 Low → 4 Critical)"})
                    fig_severity.update_layout(height=340, margin=dict(l=20,r=20,t=60,b=70), yaxis=dict(dtick=1, range=[0,4.5]))
                    st.plotly_chart(fig_severity, use_container_width=True)

            st.markdown("### Railway Information")
            st.dataframe(source_table(selected_rows), use_container_width=True, hide_index=True)

        # -------------------------------------------------
        # COMBINED / SINGLE BLOCK
        # -------------------------------------------------
        elif selected_nav == "combined":
            render_html(f"""
                <div class="section-title">🔗 {'Combined Maintenance Block' if is_combined else 'Single Maintenance Block'}</div>
                <div class="risk-box {risk_class}">
                    <div class="risk-label">{esc(combined_id)} — {'COMBINED' if is_combined else 'SINGLE'}</div>
                    <p><span class="white-bold">Selected train:</span> {train_name} / {train_no}</p>
                    <p><span class="white-bold">Maintenance window:</span> {combined_window:g} hours</p>
                    <p><span class="white-bold">Work occupied:</span> {combined_occupied:g} hours &nbsp; | &nbsp; <span class="white-bold">Remaining:</span> {combined_remaining:g} hours</p>
                    <p><span class="white-bold">Available maintenance periods:</span> {esc(row.get("combined_maintenance_intervals", ""))}</p>
                    <p><span class="white-bold">Department workload:</span> {combined_dept_hours or '—'}</p>
                    <p><span class="white-bold">Department remaining capacity:</span> {combined_dept_remaining or '—'}</p>
                </div>
            """)

            if len(linked_group_summary) > 1:
                st.markdown("### Blocks linked to the selected train")
                st.dataframe(pd.DataFrame(linked_group_summary), use_container_width=True, hide_index=True)

            if is_combined:
                st.markdown("### Departments and equipment in this combined block")
                dep_rows = []
                for _, member in combined_group_members.iterrows():
                    dep_rows.append({
                        "Train No": str(member.get("Train No", "")),
                        "Train Name": str(member.get("Train Name", "")),
                        "Department": str(member.get("maintenance department", "")),
                        "Equipment": str(member.get("equipment", "")),
                        "Maintenance Work": str(member.get("maintenance work", "")),
                        "Required Hours": float(member.get("maintenance_duration", 0) or 0),
                    })
                st.dataframe(pd.DataFrame(dep_rows), use_container_width=True, hide_index=True)

            st.markdown("### Railway information for all blocks linked to the selected train")
            st.dataframe(source_table(combined_members), use_container_width=True, hide_index=True)

            if timeline_items:
                timeline_df = pd.DataFrame([
                    {
                        "Department": x.get("department", ""),
                        "Start hour": x.get("start_offset_hours", ""),
                        "End hour": x.get("end_offset_hours", ""),
                    } for x in timeline_items if isinstance(x, dict)
                ])
                if not timeline_df.empty:
                    st.markdown("### Department timeline")
                    st.dataframe(timeline_df, use_container_width=True, hide_index=True)

        # -------------------------------------------------
        # OPPORTUNITY RADAR
        # -------------------------------------------------
        elif selected_nav == "radar":
            render_html(f"""
                <div class="section-title">🔮 Opportunity Radar</div>
                <div class="info-box">
                    <div class="info-box-title">🔮 Remaining Maintenance Opportunities</div>
                    <p><span class="white-bold">Maintenance possession:</span> {combined_window:g} hours</p>
                    <p><span class="white-bold">Department remaining capacity:</span> {combined_dept_remaining or '—'}</p>
                </div>
            """)
            if radar_items:
                for item in radar_items:
                    if not isinstance(item, dict):
                        continue
                    render_html(f"""
                        <div class="info-box">
                            <div class="info-box-title">📡 {esc(item.get('department',''))}</div>
                            <p><span class="white-bold">Possible future problem:</span> {esc(item.get('future_problem',''))}</p>
                            <p><span class="white-bold">Work:</span> {esc(item.get('recommended_work',''))}</p>
                            <p><span class="white-bold">Equipment:</span> {esc(item.get('equipment',''))}</p>
                            <p><span class="white-bold">Work time:</span> {float(item.get('estimated_hours',0) or 0):g} hours &nbsp; | &nbsp; <span class="green">Fits remaining department capacity</span></p>
                        </div>
                    """)
            else:
                render_html("""
                    <div class="info-box">
                        <div class="info-box-title">No additional opportunity identified</div>
                        <p>No suitable future maintenance work was identified that fits the remaining department capacity.</p>
                    </div>
                """)

        # -------------------------------------------------
        # OPTIMIZER
        # -------------------------------------------------
        elif selected_nav == "optimizer":
            render_html(f"""
                <div class="section-title">⚙️ Opportunity Optimizer</div>
                <div class="info-box">
                    <div class="info-box-title">⚙️ Existing Optimization Intelligence</div>
                    <p>Optimization result for the selected train and its formed block.</p>
                    <p><span class="white-bold">Optimization score:</span> <span class="gold">{optimizer_score:.2f}</span></p>
                    <p><span class="white-bold">Recommended action:</span> <span class="green">{recommended_action}</span></p>
                    <p><span class="white-bold">Equipment:</span> {equipment} &nbsp; | &nbsp; <span class="white-bold">Department:</span> {dept}</p>
                    <p><span class="white-bold">Location:</span> {station} &nbsp; | &nbsp; <span class="white-bold">Planned time:</span> {planned_day}, {opt_start} - {opt_end}</p>
                </div>
            """)

        # -------------------------------------------------
        # TIME INTELLIGENCE
        # -------------------------------------------------
        elif selected_nav == "time":
            render_html(f"""
                <div class="section-title">⏱️ Time Intelligence</div>
                <div class="info-box">
                    <div class="info-box-title">⏱️ Train Movement & Maintenance Availability</div>
                    <p><span class="white-bold">Train arrival:</span> {arr} &nbsp; | &nbsp; <span class="white-bold">Train departure:</span> {dep}</p>
                    <p><span class="white-bold">Maintenance work duration:</span> <span class="gold">{duration_text}</span></p>
                    <p><span class="white-bold">Maintenance window:</span> <span class="gold">{combined_window:g} hours</span></p>
                    <p><span class="white-bold">Available maintenance periods:</span> {esc(row.get("combined_maintenance_intervals", ""))}</p>
                    <p><span class="white-bold">Combined block occupied:</span> {combined_occupied:g} hours &nbsp; | &nbsp; <span class="white-bold">Block remaining:</span> <span class="green">{combined_remaining:g} hours</span></p>
                </div>
                <div class="info-box">
                    <div class="info-box-title">Department Capacity</div>
                    <p>{combined_dept_remaining or 'No department capacity data'}</p>
                </div>
            """)

        # -------------------------------------------------
        # WHAT IF
        # -------------------------------------------------
        elif selected_nav == "whatif":
            render_html(f"""
                <div class="section-title">🧪 What-If Analysis</div>
                <div class="info-box">
                    <div class="info-box-title">🧪 Combined Block Scenario</div>
                    <p><span class="white-bold">Maintenance possession window:</span> {combined_window:g} hours</p>
                    <p><span class="white-bold">Combined block occupied:</span> {combined_occupied:g} hours</p>
                    <p><span class="white-bold">Combined block remaining:</span> {combined_remaining:g} hours</p>
                    <p>Test: the combined block is checked against its actual maintenance availability after train movement. If the revised department workload cannot fit the available time, the scenario is marked <span class="pink">CONFLICT</span>.</p>
                </div>
            """)
            if department_capacity_rows:
                st.dataframe(pd.DataFrame(department_capacity_rows), use_container_width=True, hide_index=True)
            if combined_group_members.shape[0] > 1 and combined_occupied > combined_window:
                st.error("CONFLICT: the formed combined block exceeds the available maintenance possession window.")

        # -------------------------------------------------
        # BEFORE & AFTER
        # -------------------------------------------------
        elif selected_nav == "before_after":
            comparison_table, chart_df, comparison_summary = build_before_after(data)

            manual_hours = float(comparison_summary.get("manual_span", 0.0) or 0.0)
            ai_hours = float(comparison_summary.get("ai_span", 0.0) or 0.0)
            saved_hours = max(0.0, manual_hours - ai_hours)

            # Relative asset-availability index: the manual plan is the
            # baseline (lowest availability), while every hour saved by AI
            # planning increases the relative availability index.
            if manual_hours > 0:
                manual_asset = 0.0
                ai_asset = max(0.0, min(100.0, (saved_hours / manual_hours) * 100.0))
            else:
                manual_asset = 0.0
                ai_asset = 100.0

            render_html(f"""
                <div class="section-title">📈 Before &amp; After Comparison</div>
                <div class="info-box">
                    <div class="info-box-title">✨ Manual Planning vs AI Planning</div>
                    <p>Same maintenance work is retained. The improvement comes from coordinated AI block planning: <span class="pink">less occupied time</span> and therefore <span class="cyan">more asset availability</span>.</p>
                </div>
            """)

            # Two visual comparison cards — no table.
            c1, c2 = st.columns(2)
            with c1:
                render_html(f"""
                    <div class="info-box" style="min-height:205px;border:1px solid rgba(255,139,171,.35);">
                        <div class="info-box-title">🧑‍🔧 BEFORE — MANUAL</div>
                        <p style="font-size:30px;margin:8px 0;"><span class="pink">{manual_hours:.1f} h</span></p>
                        <p><span class="pink">Time consumed: HIGH</span></p>
                        <p><span class="pink">Asset availability: LOW</span></p>
                        <p>Each maintenance task is planned separately, so occupied planning time remains high.</p>
                    </div>
                """)
            with c2:
                render_html(f"""
                    <div class="info-box" style="min-height:205px;border:1px solid rgba(85,220,255,.35);">
                        <div class="info-box-title">🤖 AFTER — AI</div>
                        <p style="font-size:30px;margin:8px 0;"><span class="cyan">{ai_hours:.1f} h</span></p>
                        <p><span class="cyan">Time consumed: LOWER</span></p>
                        <p><span class="cyan">Asset availability: HIGHER</span></p>
                        <p>Compatible work is coordinated into shared maintenance blocks, reducing occupied time.</p>
                    </div>
                """)

            render_html(f"""
                <div class="info-box" style="text-align:center;border:1px solid rgba(255,209,102,.30);">
                    <div class="info-box-title">🚀 AI Improvement</div>
                    <p style="font-size:24px;"><span class="gold">{saved_hours:.1f} hours saved</span></p>
                    <p><span class="gold">Lower time consumed → higher asset availability</span></p>
                </div>
            """)

            if PLOTLY_AVAILABLE:
                # Chart 1: direct two-point comparison of occupied time.
                time_compare = pd.DataFrame({
                    "Plan": ["Before — Manual", "After — AI"],
                    "Occupied Time (hours)": [manual_hours, ai_hours],
                })
                fig_time = px.line(
                    time_compare,
                    x="Plan",
                    y="Occupied Time (hours)",
                    markers=True,
                    title="⏱️ Occupied Maintenance Planning Time — Lower is Better",
                    labels={"Plan":"Planning method", "Occupied Time (hours)":"Hours"},
                )
                fig_time.update_traces(line=dict(width=5), marker=dict(size=14))
                fig_time.update_layout(
                    height=380,
                    margin=dict(l=25, r=25, t=70, b=45),
                    hovermode="x unified",
                    showlegend=False,
                    yaxis=dict(rangemode="tozero"),
                )
                st.plotly_chart(fig_time, use_container_width=True)

                # Chart 2: direct two-point comparison of relative asset availability.
                asset_compare = pd.DataFrame({
                    "Plan": ["Before — Manual", "After — AI"],
                    "Relative Asset Availability": [manual_asset, ai_asset],
                })
                fig_asset = px.line(
                    asset_compare,
                    x="Plan",
                    y="Relative Asset Availability",
                    markers=True,
                    title="🛠️ Asset Availability — Higher is Better",
                    labels={"Plan":"Planning method", "Relative Asset Availability":"Availability index"},
                )
                fig_asset.update_traces(line=dict(width=5), marker=dict(size=14))
                fig_asset.update_layout(
                    height=380,
                    margin=dict(l=25, r=25, t=70, b=45),
                    hovermode="x unified",
                    showlegend=False,
                    yaxis=dict(range=[0, 100], dtick=20),
                )
                st.plotly_chart(fig_asset, use_container_width=True)
            else:
                st.info("Plotly is not available. Install plotly to display the visual Before/After comparison.")

            # Compact comparison summary below the graphs — intentionally not a table.
            render_html(f"""
                <div class="info-box">
                    <div class="info-box-title">🔎 What changed?</div>
                    <p><span class="pink">BEFORE:</span> {manual_hours:.1f} h occupied → <span class="pink">HIGH time consumption / LOW asset availability.</span></p>
                    <p><span class="cyan">AFTER:</span> {ai_hours:.1f} h occupied → <span class="cyan">LOWER time consumption / HIGHER asset availability.</span></p>
                    <p><span class="gold">DIFFERENCE:</span> {saved_hours:.1f} h of occupied planning time saved by coordinated AI planning.</p>
                </div>
            """)

        # -------------------------------------------------
        # HUMAN DECISION
        # -------------------------------------------------
        elif selected_nav == "human":
            render_html(f"""
                <div class="section-title">👤 Human Final Decision</div>
                <div class="info-box">
                    <div class="info-box-title">👤 Human Approval Layer</div>
                    <p>AI recommends. Humans decide. The decision below applies to <span class="cyan">{train_name} / {train_no}</span>.</p>
                    <p><span class="white-bold">Current risk:</span> <span class="pink">{risk_level}</span> &nbsp; | &nbsp; <span class="white-bold">Recommended action:</span> {recommended_action}</p>
                </div>
            """)
            decision_options = ["✅ APPROVE AS PLANNED", "🛠️ APPROVE WITH ADJUSTMENT", "⏳ DEFER & MONITOR", "❌ REJECT RECOMMENDATION"]
            current_decision = st.session_state.decisions.get(str(row.get("block_id", "")), "")
            decision = st.radio("Choose final human decision", decision_options, index=(decision_options.index(current_decision) if current_decision in decision_options else 0), key=f"decision_{row.get('block_id','selected')}")
            if st.button("💾 FINALIZE HUMAN DECISION", use_container_width=True):
                block_key = str(row.get("block_id", ""))
                st.session_state.decisions[block_key] = decision
                # Keep the Admin UI unchanged, but persist the decision so the
                # requesting department can see Approved/Pending/Rejected.
                try:
                    persist_admin_decision(block_key, decision)
                except Exception as exc:
                    st.warning(f"Decision saved in this session, but CSV status could not be updated: {exc}")
                st.success(f"Human decision finalized for {train_name} / {train_no}: {decision}")

        # -------------------------------------------------
        # FINAL DECISION
        # -------------------------------------------------
        elif selected_nav == "final":
            final_decision = st.session_state.decisions.get(str(row.get("block_id", "")), "Pending Human Decision")
            render_html("""
                <div class="section-title">📋 Final Decision</div>
                <div class="info-box">
                    <div class="info-box-title">📋 Final Railway Maintenance Decision</div>
                    <p>The selected train's final decision is shown below. Source railway information remains available in the Combined / Single Block section.</p>
                </div>
            """)
            final_view = pd.DataFrame([{
                "Train No": str(row.get("Train No", "")),
                "Train Name": str(row.get("Train Name", "")),
                "Station Name": str(row.get("Station Name", "")),
                "maintenance department": str(row.get("maintenance department", "")),
                "equipment": str(row.get("equipment", "")),
                "maintenance work": str(row.get("maintenance work", "")),
                "maintenance date": str(row.get("maintenance date", "")),
                "Risk Level": risk_level,
                "AI Priority": f"{ai_priority:.1f}/100",
                "Optimized Time": f"{planned_day} {opt_start} - {opt_end}",
                "Human Decision": final_decision,
            }])
            st.dataframe(final_view, use_container_width=True, hide_index=True)

    render_html("""
        <div class="disclaimer">
            <b>⚠️ SIH DEMO PROJECT DISCLAIMER</b><br><br>
            RAIL-MIND is a Smart India Hackathon demonstration project. The uploaded CSV is used as the source dataset for this demo. AI recommendations are for demonstration and must not be treated as live railway operational instructions.
        </div>
    """)
