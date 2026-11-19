import streamlit as st
import pandas as pd
import datetime
import re
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import io
import time
import tempfile
from models import SessionLocal, BudgetLineItem, PendingReview, BudgetItem, RawDocument, PF4CCategory
from search import search_budget_items, explain_match
from pipeline import process_file, sync_weights_from_categories, clear_pf4c_cache
from db_setup import init_db

st.set_page_config(page_title="UNICEF Thailand: Child Budget Tagging (PF4C)", layout="wide")

# UNICEF Brand Book 4.0 Official Color Palette
# Primary: #00AEEF (UNICEF Blue — Dominant)
# Neutrals: #FFFFFF (White), #000000 (Black)
# 5 Official Accent Colours: #98DFF9 (Light Cyan), #2653B9 (Royal Blue), #014C45 (Deep Teal), #FFC20E (Golden Yellow), #FF7100 (Vibrant Orange)
UNICEF_COLORS = {
    "Direct": "#00AEEF",       # UNICEF Primary Blue
    "Indirect": "#98DFF9",     # UNICEF Accent Light Cyan (Secondary Child-related)
    "Unrelated": "#FF7100",    # UNICEF Accent Vibrant Orange (Non-child / Unrelated)
}

CATEGORY_PALETTE = [
    "#00AEEF",  # UNICEF Primary Blue (Pantone Process Cyan)
    "#2653B9",  # UNICEF Accent Royal Blue (Pantone 2728)
    "#014C45",  # UNICEF Accent Deep Teal Green (Pantone 3302C)
    "#FFC20E",  # UNICEF Accent Golden Yellow (Pantone 7548)
    "#FF7100",  # UNICEF Accent Vibrant Orange
    "#98DFF9",  # UNICEF Accent Light Cyan (Pantone 304)
]

THAI_SOCIAL_MINISTRIES = [
    "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)",
    "กระทรวงศึกษาธิการ (MoE)",
    "กระทรวงสาธารณสุข (MoPH)",
    "กระทรวงมหาดไทย (MoI)",
    "กระทรวงแรงงาน (MoL)",
    "กระทรวงยุติธรรม (MoJ)",
    "กระทรวงการอุดมศึกษา วิทยาศาสตร์ วิจัยและนวัตกรรม (MHESI)",
    "กระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม (MDES)",
    "งบกลาง (Central Fund) / องค์กรปกครองส่วนท้องถิ่น (อปท.)",
    "Other / Custom Ministry (โปรดระบุ)..."
]

st.markdown("""
<style>
    /* Main background & typography */
    .stApp {
        background-color: #FFFFFF;
        color: #000000;
    }
    /* UNICEF Brand Book 4.0 Header Banner (#00AEEF dominant + 5-colour accent ribbon) */
    .unicef-banner-wrap {
        border-radius: 12px;
        overflow: hidden;
        margin-bottom: 1.35rem;
        box-shadow: 0 6px 18px rgba(0, 174, 239, 0.22);
        border: 1px solid #98DFF9;
    }
    .unicef-banner {
        background: linear-gradient(120deg, #00AEEF 0%, #00AEEF 68%, #2653B9 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        position: relative;
    }
    .unicef-banner-badge {
        display: inline-block;
        background-color: #FFC20E;
        color: #000000;
        font-weight: 800;
        font-size: 0.74rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 0.45rem;
    }
    .unicef-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.8rem !important;
        margin: 0 0 0.25rem 0 !important;
        font-weight: 800 !important;
    }
    .unicef-banner p {
        color: #FFFFFF !important;
        opacity: 0.95;
        margin: 0 !important;
        font-size: 0.96rem !important;
    }
    .unicef-accent-ribbon {
        display: grid;
        grid-template-columns: 2fr 1fr 1fr 1fr 1fr 1fr;
        height: 7px;
        width: 100%;
    }
    .unicef-accent-ribbon span:nth-child(1) { background-color: #00AEEF; }
    .unicef-accent-ribbon span:nth-child(2) { background-color: #98DFF9; }
    .unicef-accent-ribbon span:nth-child(3) { background-color: #2653B9; }
    .unicef-accent-ribbon span:nth-child(4) { background-color: #014C45; }
    .unicef-accent-ribbon span:nth-child(5) { background-color: #FFC20E; }
    .unicef-accent-ribbon span:nth-child(6) { background-color: #FF7100; }

    /* KPI Metric Cards with Brand Book 4.0 Multi-Accent Borders */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F2FBFE 100%);
        border: 1px solid #98DFF9;
        border-top: 4px solid #00AEEF;
        border-left: 6px solid #00AEEF;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 3px 10px rgba(0, 174, 239, 0.08);
    }
    div[data-testid="stHorizontalBlock"] > div:nth-of-type(1) div[data-testid="stMetric"] {
        border-left-color: #00AEEF;
        border-top-color: #00AEEF;
    }
    div[data-testid="stHorizontalBlock"] > div:nth-of-type(2) div[data-testid="stMetric"] {
        border-left-color: #2653B9;
        border-top-color: #2653B9;
    }
    div[data-testid="stHorizontalBlock"] > div:nth-of-type(3) div[data-testid="stMetric"] {
        border-left-color: #014C45;
        border-top-color: #FFC20E;
    }
    div[data-testid="stHorizontalBlock"] > div:nth-of-type(4) div[data-testid="stMetric"] {
        border-left-color: #FF7100;
        border-top-color: #FF7100;
    }
    div[data-testid="stMetricLabel"] > div {
        color: #2653B9 !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #000000 !important;
        font-weight: 800 !important;
    }
    /* Subheaders & Section Accents */
    h2, h3 {
        color: #014C45 !important;
    }
    h4 {
        color: #2653B9 !important;
    }
    /* Tabs styling with Brand Book Accents (Streamlit React Aria stTab + BaseWeb fallback) */
    [data-testid="stTab"],
    button[data-baseweb="tab"] {
        font-weight: 700 !important;
        color: #014C45 !important;
    }
    [data-testid="stTab"][aria-selected="true"],
    [data-testid="stTab"][data-selected],
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #00AEEF !important;
    }
    [data-testid="stTab"][aria-selected="true"] .react-aria-SelectionIndicator,
    [data-testid="stTab"][data-selected] .react-aria-SelectionIndicator {
        background-color: #FF7100 !important;
        height: 3px !important;
    }
    /* Push the 7th tab (id="6", the ⚙️ icon) to the far right edge of the tab bar and disable scroll arrows */
    [data-testid="stTabs"] [role="tablist"] {
        display: flex !important;
        width: 100% !important;
        overflow-x: hidden !important;
    }
    [data-testid="stTabsScrollRight"],
    [data-testid="stTabsScrollLeft"] {
        display: none !important;
    }
    [data-testid="stTab"][id="6"],
    [role="tablist"] > [data-testid="stTab"]:nth-child(7),
    div[data-baseweb="tab-list"] > button[data-baseweb="tab"]:nth-of-type(7) {
        margin-left: auto !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding-left: 8px !important;
        padding-right: 4px !important;
    }
    [data-testid="stTab"][id="6"] p {
        font-size: 1.25rem !important;
    }
    /* Make all selectboxes strictly click-to-pick (disable typing cursor & text modification) */
    div[data-baseweb="select"] input {
        cursor: pointer !important;
        caret-color: transparent !important;
        user-select: none !important;
        pointer-events: none !important;
    }
    div[data-baseweb="select"] {
        cursor: pointer !important;
    }
    /* Read-only AI Settings Status Cards */
    .ai-status-card {
        background-color: #F2FBFE;
        border: 1px solid #98DFF9;
        border-left: 5px solid #00AEEF;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    .ai-status-card.accent-royal {
        border-left-color: #2653B9;
    }
    .ai-status-card.accent-teal {
        border-left-color: #014C45;
    }
    .ai-status-card.accent-orange {
        border-left-color: #FF7100;
    }
    .ai-status-label {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        color: #2653B9;
        letter-spacing: 0.04em;
        margin-bottom: 3px;
    }
    .ai-status-value {
        font-size: 1.02rem;
        font-weight: 800;
        color: #000000;
        font-family: monospace;
        word-break: break-all;
    }
    .ai-status-sub {
        font-size: 0.78rem;
        color: #014C45;
        margin-top: 3px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def setup_database():
    try:
        init_db()
    except Exception as e:
        st.error(f"Failed to initialize database: {e}")

setup_database()

@st.cache_data(ttl=60)
def get_pf4c_categories_from_db(active_only=False):
    db = SessionLocal()
    try:
        q = db.query(PF4CCategory)
        if active_only:
            q = q.filter(PF4CCategory.is_active == True)
        cats = q.order_by(PF4CCategory.id).all()
        return [{
            "id": c.id,
            "name": c.name,
            "relevance_tier": c.relevance_tier,
            "default_weight": float(c.default_weight or 0.0),
            "keywords": c.keywords or "",
            "is_active": bool(c.is_active)
        } for c in cats]
    finally:
        db.close()

def get_mock_pf4c_demo_dataframe(cat_weights: dict) -> pd.DataFrame:
    """Provides realistic multi-ministry and multi-year (2567-2569) mock data for testing before Programme Team finalizes inputs."""
    mock_specs = [
        # Ministry of Social Development and Human Security (พม.)
        (2567, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- โครงการเงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด (Child Support Grant)", "Early Childhood Development", "Child & Family Poverty", 16850.0),
        (2568, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- โครงการเงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด (Child Support Grant)", "Early Childhood Development", "Child & Family Poverty", 17420.5),
        (2569, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- โครงการเงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด (Child Support Grant)", "Early Childhood Development", "Child & Family Poverty", 18150.8),
        (2567, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- แผนงานคุ้มครองและพัฒนาสวัสดิภาพเด็กและเยาวชนในครอบครัวเปราะบาง", "Child Protection", "Child & Family Poverty", 2410.0),
        (2568, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- แผนงานคุ้มครองและพัฒนาสวัสดิภาพเด็กและเยาวชนในครอบครัวเปราะบาง", "Child Protection", "Child & Family Poverty", 2680.4),
        (2569, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- แผนงานคุ้มครองและพัฒนาสวัสดิภาพเด็กและเยาวชนในครอบครัวเปราะบาง", "Child Protection", "Child & Family Poverty", 2950.2),
        (2568, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- โครงการแก้ไขปัญหาความยากจนและพัฒนาครอบครัวรายได้น้อย", "Child & Family Poverty", "Social Welfare & Community Support", 4120.0),
        (2569, "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์ (MSDHS)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- โครงการแก้ไขปัญหาความยากจนและพัฒนาครอบครัวรายได้น้อย", "Child & Family Poverty", "Social Welfare & Community Support", 4580.6),

        # Ministry of Education (ศธ.)
        (2567, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- โครงการสนับสนุนค่าใช้จ่ายในการจัดการศึกษาตั้งแต่ระดับอนุบาลจนจบการศึกษาขั้นพื้นฐาน", "Education", "Early Childhood Development", 84200.0),
        (2568, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- โครงการสนับสนุนค่าใช้จ่ายในการจัดการศึกษาตั้งแต่ระดับอนุบาลจนจบการศึกษาขั้นพื้นฐาน", "Education", "Early Childhood Development", 86500.0),
        (2569, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- โครงการสนับสนุนค่าใช้จ่ายในการจัดการศึกษาตั้งแต่ระดับอนุบาลจนจบการศึกษาขั้นพื้นฐาน", "Education", "Early Childhood Development", 89450.0),
        (2567, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- กองทุนเพื่อความเสมอภาคทางการศึกษา (กสศ.) สำหรับเด็กยากจนพิเศษ", "Education", "Child & Family Poverty", 6100.0),
        (2568, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- กองทุนเพื่อความเสมอภาคทางการศึกษา (กสศ.) สำหรับเด็กยากจนพิเศษ", "Education", "Child & Family Poverty", 6550.0),
        (2569, "กระทรวงศึกษาธิการ (MoE)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- กองทุนเพื่อความเสมอภาคทางการศึกษา (กสศ.) สำหรับเด็กยากจนพิเศษ", "Education", "Child & Family Poverty", 7120.0),

        # Ministry of Public Health (สธ.)
        (2567, "กระทรวงสาธารณสุข (MoPH)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- แผนงานอนามัยแม่และเด็ก การสร้างเสริมภูมิคุ้มกันโรคและโภชนาการทารก", "Maternal & Child Health", "Early Childhood Development", 11200.0),
        (2568, "กระทรวงสาธารณสุข (MoPH)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- แผนงานอนามัยแม่และเด็ก การสร้างเสริมภูมิคุ้มกันโรคและโภชนาการทารก", "Maternal & Child Health", "Early Childhood Development", 11890.0),
        (2569, "กระทรวงสาธารณสุข (MoPH)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- แผนงานอนามัยแม่และเด็ก การสร้างเสริมภูมิคุ้มกันโรคและโภชนาการทารก", "Maternal & Child Health", "Early Childhood Development", 12640.0),
        (2568, "กระทรวงสาธารณสุข (MoPH)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- โครงการดูแลสุขภาพจิตเด็กและวัยรุ่นและป้องกันความรุนแรงในครอบครัว", "Maternal & Child Health", "Child Protection", 1850.0),
        (2569, "กระทรวงสาธารณสุข (MoPH)", "ยุทธศาสตร์ด้านการพัฒนาและเสริมสร้างศักยภาพทรัพยากรมนุษย์", "- โครงการดูแลสุขภาพจิตเด็กและวัยรุ่นและป้องกันความรุนแรงในครอบครัว", "Maternal & Child Health", "Child Protection", 2310.0),

        # Ministry of Interior (มท. - Local Admin School Milk/Lunch & ECD Centers + Prior years for YoY comparison)
        (2567, "กระทรวงมหาดไทย (MoI)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- เงินอุดหนุนศูนย์พัฒนาเด็กเล็ก (ศพด.) อาหารเสริม (นม) และอาหารกลางวันโรงเรียนท้องถิ่น", "Early Childhood Development", "Maternal & Child Health", 28400.0),
        (2568, "กระทรวงมหาดไทย (MoI)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- เงินอุดหนุนศูนย์พัฒนาเด็กเล็ก (ศพด.) อาหารเสริม (นม) และอาหารกลางวันโรงเรียนท้องถิ่น", "Early Childhood Development", "Maternal & Child Health", 29650.0),
        (2569, "กระทรวงมหาดไทย (MoI)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- เงินอุดหนุนศูนย์พัฒนาเด็กเล็ก (ศพด.) อาหารเสริม (นม) และอาหารกลางวันโรงเรียนท้องถิ่น", "Early Childhood Development", "Maternal & Child Health", 31120.0),
        (2567, "กระทรวงมหาดไทย (MoI)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- แผนงานพัฒนาเศรษฐกิจฐานรากและแก้ไขปัญหาความยากจนระดับครัวเรือน", "Child & Family Poverty", "Social Welfare & Community Support", 12300.0),
        (2568, "กระทรวงมหาดไทย (MoI)", "ยุทธศาสตร์ด้านการสร้างโอกาสและความเสมอภาคทางสังคม", "- แผนงานพัฒนาเศรษฐกิจฐานรากและแก้ไขปัญหาความยากจนระดับครัวเรือน", "Child & Family Poverty", "Social Welfare & Community Support", 13100.0),
    ]

    rows = []
    for idx, (fy, min_name, strat, proj, p_cat, s_cat, amt_m) in enumerate(mock_specs, start=9000):
        tier, weight = cat_weights.get(p_cat, ("Direct", 1.0))
        gross_baht = amt_m * 1_000_000.0
        weighted_baht = gross_baht * weight
        rows.append({
            "ID": idx,
            "Doc ID": 999,
            "Page": 1,
            "Fiscal Year": fy,
            "Ministry": min_name,
            "Department / Agency": strat,
            "Strategic Plan": strat,
            "Project / Plan Name": f"[MOCK] {proj}",
            "PF4C Category": p_cat,
            "Secondary Category": s_cat or "-",
            "Relevance Tier": tier,
            "Child Weight (%)": round(weight * 100, 1),
            "Child Weight": weight,
            "Raw Amount": amt_m,
            "Unit": "ล้านบาท",
            "Budget Amount": gross_baht,
            "Budget (Million Baht)": amt_m,
            "Weighted Child Budget": weighted_baht,
            "Weighted Child Budget (Million Baht)": amt_m * weight,
            "Granularity": "project_output",
            "Is Summary Row": False,
            "Confidence": 0.92,
            "Verified": True,
            "Source": "🧪 Mock Demo"
        })
    return pd.DataFrame(rows)

def fix_thai_spelling_glitches(text: str) -> str:
    """Normalizes broken Thai Sara Am (ำ) and misplaced tone marks from PDF extractors."""
    if not text:
        return text
    # 1. Broken Sara Am with tone marks (e.g. ต ่า -> ต่ำ, น ้ำ -> น้ำ)
    text = re.sub(r'([ก-ฮ])\s+([\u0e48-\u0e4b])\s*า', r'\1\2ำ', text)
    text = re.sub(r'([ก-ฮ])([\u0e48-\u0e4b])\s+า', r'\1\2ำ', text)
    # 2. Spurious space in เป้าหมาย (e.g. ป้ าหมาย -> เป้าหมาย)
    text = re.sub(r'ป้\s+าหมาย', 'เป้าหมาย', text)
    # 3. Broken Sara Am without tone marks (e.g. ด า -> ดำ, อ า -> อำ, ส า -> สำ, ก า -> กำ, ต า -> ตำ, ท า -> ทำ)
    text = re.sub(r'([ก-ฮ])\s+า', r'\1ำ', text)
    # 4. Nikhahit + Sara Aa (ํ + า -> ำ)
    text = re.sub(r'\u0e4d\s*า', 'ำ', text)
    return text

@st.cache_data(ttl=20)
def get_budget_data():
    db = SessionLocal()
    try:
        data = db.query(BudgetLineItem).all()
        if not data:
            return pd.DataFrame()

        cat_weights = {c["name"]: (c["relevance_tier"], c["default_weight"]) for c in get_pf4c_categories_from_db()}

        rows = []
        for item in data:
            pillar = item.pf4c_pillar or "Non-Child"
            tier = item.relevance_tier or "Unrelated"
            weight = item.child_weight
            # Only fallback to category default weight if item doesn't have an explicit weight
            if weight is None and pillar in cat_weights:
                tier = cat_weights[pillar][0]
                weight = cat_weights[pillar][1]
            elif weight is None:
                weight = 0.0
            weight = float(weight)
            gross_baht = float(item.budget_amount or 0.0)
            weighted_baht = gross_baht * weight

            ministry_label = item.ministry if item.ministry and item.ministry != "Unknown" else "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์"

            # Clean Department / Agency name from hierarchy or strategic_plan
            hp = item.hierarchy_path
            raw_dept = hp[0] if (hp and len(hp) > 0) else (item.strategic_plan or "Unknown")
            dept_clean = re.sub(r'^\(\s*\d+\s*\)\s*', '', str(raw_dept)).strip()
            if not dept_clean or dept_clean in ("Unknown", "General Plan"):
                dept_clean = item.strategic_plan or "Unknown"

            cleaned_dept = fix_thai_spelling_glitches(dept_clean)
            cleaned_proj = fix_thai_spelling_glitches(item.project_name or "Unknown")

            rows.append({
                "ID": item.id,
                "Doc ID": item.document_id,
                "Page": item.page_number,
                "Fiscal Year": item.fiscal_year,
                "Ministry": ministry_label,
                "Department / Agency": cleaned_dept,
                "Strategic Plan": cleaned_dept,
                "Project / Plan Name": cleaned_proj,
                "PF4C Category": pillar,
                "Secondary Category": item.secondary_pillar or "-",
                "Relevance Tier": tier,
                "Child Weight (%)": round(weight * 100, 1),
                "Child Weight": weight,
                "Raw Amount": item.raw_amount if item.raw_amount is not None else (gross_baht / 1e6 if item.original_unit == "ล้านบาท" else gross_baht),
                "Unit": item.original_unit or "ล้านบาท",
                "Budget Amount": gross_baht,
                "Budget (Million Baht)": gross_baht / 1_000_000.0,
                "Weighted Child Budget": weighted_baht,
                "Weighted Child Budget (Million Baht)": weighted_baht / 1_000_000.0,
                "Granularity": item.granularity_level or "plan_or_project",
                "Is Summary Row": bool(item.is_summary_row),
                "Confidence": round(float(item.similarity_confidence or 0.0), 3),
                "Verified": bool(item.is_verified),
                "Source": "📄 Extracted PDF"
            })
        return pd.DataFrame(rows)
    finally:
        db.close()

def apply_table_tier_styling(df: pd.DataFrame):
    """Applies subtle pastel row tint and pill badge styling to the Relevance Tier column."""
    if df.empty:
        return df

    def highlight_rows(row):
        tier = row.get("Relevance Tier")
        if tier == "Direct":
            # Subtle UNICEF light blue tint
            return ["background-color: #F0F9FF;"] * len(row)
        elif tier == "Indirect":
            # Subtle UNICEF light cyan tint
            return ["background-color: #F0FDFA;"] * len(row)
        elif tier == "Unrelated":
            # Very subtle warm peach tint
            return ["background-color: #FFFDF9;"] * len(row)
        return [""] * len(row)

    def style_tier_cell(val):
        if val == "Direct":
            return "background-color: #BAE6FD; color: #0369A1; font-weight: 700; border-radius: 4px;"
        elif val == "Indirect":
            return "background-color: #A5F3FC; color: #0E7490; font-weight: 700; border-radius: 4px;"
        elif val == "Unrelated":
            return "background-color: #FFEDD5; color: #C2410C; font-weight: 700; border-radius: 4px;"
        return ""

    def style_weight_cell(val):
        try:
            v = float(val)
            if v >= 100.0:
                return "color: #0369A1; font-weight: 700;"
            elif v > 0.0:
                return "color: #0E7490; font-weight: 700;"
            else:
                return "color: #94A3B8;"
        except Exception:
            return ""

    styler = df.style.apply(highlight_rows, axis=1)
    if "Relevance Tier" in df.columns:
        styler = styler.map(style_tier_cell, subset=["Relevance Tier"])
    if "Child Weight (%)" in df.columns:
        styler = styler.map(style_weight_cell, subset=["Child Weight (%)"])
    return styler

@st.cache_data(ttl=20)
def get_pending_reviews():
    from sqlalchemy.orm import joinedload
    db = SessionLocal()
    try:
        data = db.query(PendingReview).options(joinedload(PendingReview.document)).all()
        if not data:
            return []

        results = []
        for item in data:
            results.append({
                "id": item.id,
                "document_id": item.document_id,
                "page_number": item.page_number,
                "raw_text": item.raw_text,
                "extracted_numbers": item.extracted_numbers,
                "reason": item.reason,
                "filename": item.document.filename if item.document else "Unknown"
            })
        return results
    finally:
        db.close()

def get_all_raw_chunks(doc_id=None):
    from sqlalchemy.orm import joinedload
    db = SessionLocal()
    try:
        query = db.query(BudgetItem).options(joinedload(BudgetItem.document))
        if doc_id:
            query = query.filter(BudgetItem.document_id == doc_id)
        data = query.limit(500).all()
        if not data:
            return pd.DataFrame()
        return pd.DataFrame([{
            "ID": item.id,
            "Filename": item.document.filename if item.document else "Unknown",
            "Page": item.page_number,
            "Semantic Text Chunk": item.thai_text,
            "Extracted Numbers": item.numerical_data
        } for item in data])
    finally:
        db.close()

def get_document_list():
    db = SessionLocal()
    try:
        docs = db.query(RawDocument.id, RawDocument.filename).all()
        return [{"id": d.id, "filename": d.filename} for d in docs]
    finally:
        db.close()

@st.cache_data(ttl=20)
def get_raw_tables():
    db = SessionLocal()
    try:
        data = db.query(RawDocument).all()
        tables_list = []
        for doc in data:
            if doc.raw_tables:
                for t in doc.raw_tables:
                    tables_list.append({
                        "Doc ID": doc.id,
                        "Filename": doc.filename,
                        "Page": t.get("page", "Unknown"),
                        "table_json": t.get("table_json", "[]"),
                        "table_html": t.get("table_html", None)
                    })
        return tables_list
    finally:
        db.close()


@st.dialog("⚠️ Confirm Database Reset")
def confirm_clear_database_dialog():
    st.warning(
        "This will permanently delete **all uploaded PDF/DOCX data** from the database:\n"
        "- `raw_documents`\n"
        "- `budget_line_items`\n"
        "- `budget_items`\n"
        "- `semantic_embeddings`\n"
        "- `pending_reviews`\n\n"
        "🛡️ **Preserved (Untouched):** PF4C Categories & Weights (`pf4c_categories`), Ministry List, and AI Settings."
    )
    pwd = st.text_input("Enter confirmation password to proceed:", type="password", placeholder="Type confirmation password...")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🗑️ Confirm Reset", type="primary", width="stretch"):
            if pwd == "bullet":
                from sqlalchemy import text
                db = SessionLocal()
                try:
                    db.execute(text("TRUNCATE TABLE semantic_embeddings, budget_line_items, budget_items, pending_reviews, raw_documents RESTART IDENTITY CASCADE;"))
                    db.commit()
                    st.cache_data.clear()
                    st.toast("✅ Uploaded document database cleared! Master data preserved.")
                    st.rerun()
                except Exception as e:
                    db.rollback()
                    st.error(f"Database reset failed: {e}")
                finally:
                    db.close()
            else:
                st.error("❌ Incorrect password. Database was not cleared.")
    with c2:
        if st.button("Cancel", width="stretch"):
            st.rerun()

st.markdown("""
<div class="unicef-banner-wrap">
    <div class="unicef-banner">
        <span class="unicef-banner-badge">UNICEF Thailand • PF4C Intelligence</span>
        <h1>📊 Child Budget Tagging & Public Finance for Children</h1>
        <p>Direct & Indirect Child Investment Tracking across Social Protection Ministries & Fiscal Years</p>
    </div>
    <div class="unicef-accent-ribbon">
        <span></span><span></span><span></span><span></span><span></span><span></span>
    </div>
</div>
""", unsafe_allow_html=True)

tab0, tab2, tab_weights, tab1, tab5, tab_debug, tab6 = st.tabs([
    "📂 Upload & Process",
    "📈 PF4C Child Budget Dashboard",
    "⚖️ Category & Weight Manager",
    "🔍 Semantic Search",
    "⚠️ HITL Review Queue",
    "🛠️ Debug Inspector",
    "⚙️"
])

CACHE_UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads_cache")
os.makedirs(CACHE_UPLOAD_DIR, exist_ok=True)
import manifest
import toc_scanner
import importlib
importlib.reload(toc_scanner)


@st.cache_data(ttl=10)
def get_unfinished_documents():
    """Returns a list of partially processed PDF documents from manifest for instant (< 1ms) toggle response."""
    return manifest.get_all_unfinished_checkpoints()


@st.fragment
def render_ingest_tab():
    st.header("Ingest New Budget Document")
    st.write("Step-by-step workflow to upload budget documents, inspect the Table of Contents (`สารบัญ`), select Ministries or Departments `(1), (2)...`, and run extraction with Official Ceiling guardrails.")

    if "processing" not in st.session_state:
        st.session_state.processing = False

    if st.session_state.processing:
        wizard_step = 3
    else:
        wizard_step = st.session_state.get("wizard_step", 1)

    # Wizard Step Progress Stepper Bar with Animated Blinking Pulse on Active Step
    c1 = "wz-step-active" if wizard_step == 1 else ("wz-step-done" if wizard_step > 1 else "wz-step-pending")
    c2 = "wz-step-active" if wizard_step == 2 else ("wz-step-done" if wizard_step > 2 else "wz-step-pending")
    c3 = "wz-step-active" if wizard_step == 3 else "wz-step-pending"

    st.markdown(f"""
    <style>
    @keyframes pulse-ring-yellow {{
        0% {{
            box-shadow: 0 0 0 0 rgba(255, 194, 14, 0.9);
        }}
        70% {{
            box-shadow: 0 0 0 11px rgba(255, 194, 14, 0);
        }}
        100% {{
            box-shadow: 0 0 0 0 rgba(255, 194, 14, 0);
        }}
    }}
    .wz-step-active {{
        background-color: #00AEEF !important;
        animation: pulse-ring-yellow 1.8s infinite ease-out !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: 2px solid #FFC20E !important;
    }}
    .wz-step-done {{
        background-color: #28a745 !important;
        color: white !important;
        font-weight: 600 !important;
    }}
    .wz-step-pending {{
        background-color: #e9ecef !important;
        color: #6c757d !important;
        font-weight: 500 !important;
    }}
    </style>
    <div style="display: flex; gap: 10px; margin-bottom: 22px;">
        <div class="{c1}" style="flex: 1; padding: 10px 14px; border-radius: 6px; text-align: center; font-size: 0.9rem; transition: all 0.3s ease;">
            {'✅' if wizard_step > 1 else '1️⃣'} <strong>Step 1:</strong> Upload & Configuration
        </div>
        <div class="{c2}" style="flex: 1; padding: 10px 14px; border-radius: 6px; text-align: center; font-size: 0.9rem; transition: all 0.3s ease;">
            {'✅' if wizard_step > 2 else '2️⃣'} <strong>Step 2:</strong> TOC Checklist & Selection
        </div>
        <div class="{c3}" style="flex: 1; padding: 10px 14px; border-radius: 6px; text-align: center; font-size: 0.9rem; transition: all 0.3s ease;">
            {'⚙️' if wizard_step == 3 else '3️⃣'} <strong>Step 3:</strong> Extraction & Verification
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================================
    # STEP 1: Upload File, Select Year, Document Type -> Click Process / Scan
    # =========================================================================
    if wizard_step == 1:
        current_ce = datetime.datetime.now().year
        year_options = [f"{ce}/{ce + 543}" for ce in range(current_ce + 5, current_ce - 6, -1)]
        year_options.append("Auto-Detect from PDF")
        default_year_str = f"{current_ce}/{current_ce + 543}"
        default_year_idx = year_options.index(default_year_str) if default_year_str in year_options else 0

        unfinished_docs = get_unfinished_documents()
        resume_mode = st.toggle(
            f"⏯️ Resume Unfinished Document Without Re-Uploading ({len(unfinished_docs)} available)",
            value=st.session_state.get("_res_mode_val", False),
            disabled=(len(unfinished_docs) == 0),
            help="Select an unfinished document from the dropdown to continue scanning remaining departments or pages.",
            key="wz_resume_toggle"
        )
        st.session_state["_res_mode_val"] = resume_mode

        selected_unfinished = None
        uploaded_file = None

        if resume_mode and unfinished_docs:
            unfinished_labels = [u["label"] for u in unfinished_docs]
            chosen_label = st.selectbox("Select Unfinished Document to Resume", options=unfinished_labels, index=0)
            selected_unfinished = next(u for u in unfinished_docs if u["label"] == chosen_label)

            selected_year_label = st.selectbox(
                "Budget Year (CE / BE)",
                options=[selected_unfinished["budget_year_label"]],
                index=0,
                disabled=True,
                key="res_year_disabled"
            )
            doc_type = selected_unfinished.get("doc_type") or "Annual Budget Plan (เอกสารงบประมาณรายจ่ายประจำปี)"
            ministry = selected_unfinished.get("ministry") or ""
        else:
            uploaded_file = st.file_uploader(
                "Choose a PDF or DOCX file",
                type=["pdf", "docx"],
                key="wz_file_uploader",
                help="Upload official budget book PDF (e.g. 600–900 pages)."
            )
            if uploaded_file is not None:
                mb_size = len(uploaded_file.getvalue()) / (1024 * 1024)
                st.success(f"📥 **File Received & Cached:** `{uploaded_file.name}` ({mb_size:.1f} MB) — Ready to analyze!")
            else:
                st.caption("⚡ **Upload Notice:** Official budget books are multi-hundred pages (40–120 MB). Uploading takes ~2–4 seconds before appearing in the UI.")

            selected_year_label = st.selectbox(
                "Budget Year (CE / BE)",
                options=year_options,
                index=default_year_idx,
                help="Select Fiscal Year in Christian/Buddhist Era (CE/BE) format (±5 years buffer), or choose Auto-Detect."
            )
            doc_type = "Annual Budget Plan (เอกสารงบประมาณรายจ่ายประจำปี)"
            ministry = ""

        chunk_size = 25
        st.caption("ℹ️ **Page Chunking:** Automatically fixed at **25 pages per chunk** (optimal for RAM safety, progress checkpointing, and multi-page table preservation).")

        step1_btn_label = "🔎 Scan Table of Contents & Proceed to Selection ➔" if not (resume_mode and selected_unfinished) else "🔎 Inspect Unfinished Document Checklist ➔"
        step1_submitted = st.button(step1_btn_label, type="primary", key="wz_btn_step1")

        if step1_submitted:
            if not resume_mode and uploaded_file is None:
                st.error("⚠️ Please select or upload a PDF or DOCX file first.")
            else:
                # Show blocking indicator while caching & analyzing TOC
                with st.spinner("⏳ Analyzing document structure & scanning Table of Contents (`สารบัญ`)... Please wait..."):
                    if resume_mode and selected_unfinished:
                        active_pdf_path = selected_unfinished["local_path"]
                        active_filename = selected_unfinished["filename"]
                    else:
                        active_filename = os.path.basename(uploaded_file.name).replace(" ", "_")
                        active_pdf_path = os.path.join(CACHE_UPLOAD_DIR, active_filename)
                        with open(active_pdf_path, "wb") as f:
                            f.write(uploaded_file.getvalue())

                    toc_info = {"has_toc": False, "ministries": []}
                    if active_pdf_path and os.path.exists(active_pdf_path) and active_pdf_path.lower().endswith(".pdf"):
                        toc_info = toc_scanner.scan_pdf_toc_structure(active_pdf_path)

                    if selected_year_label == "Auto-Detect from PDF":
                        parsed_be_year = toc_info.get("fiscal_year") or (datetime.date.today().year + 543)
                        year_label_final = f"{parsed_be_year - 543}/{parsed_be_year}"
                    else:
                        parsed_be_year = int(selected_year_label.split("/")[1])
                        year_label_final = selected_year_label

                    st.session_state.wizard_doc_data = {
                        "filename": active_filename,
                        "local_path": active_pdf_path,
                        "budget_year": parsed_be_year,
                        "budget_year_label": year_label_final,
                        "ministry": ministry,
                        "doc_type": doc_type,
                        "chunk_size": chunk_size,
                        "is_resume": bool(resume_mode and selected_unfinished),
                        "resume_meta": selected_unfinished,
                        "toc_info": toc_info,
                    }
                    st.session_state.wizard_step = 2
                    st.rerun()

    # =========================================================================
    # STEP 2: Show Scanned Checklist with Ministries & Indented Departments
    # =========================================================================
    elif wizard_step == 2:
        doc_data = st.session_state.get("wizard_doc_data", {})
        active_filename = doc_data.get("filename", "Unknown")
        active_pdf_path = doc_data.get("local_path")
        toc_info = doc_data.get("toc_info", {"has_toc": False, "ministries": []})
        has_toc = bool(toc_info.get("has_toc") and toc_info.get("ministries"))
        selected_targets = []

        # Ensure any stale session state or uncleaned font artifacts are sanitized immediately
        for m_obj in toc_info.get("ministries", []):
            m_obj["ministry_name"] = toc_scanner._clean_toc_entity_name(m_obj.get("ministry_name", ""))
            for d_obj in m_obj.get("departments", []):
                clean_d = toc_scanner._clean_toc_entity_name(d_obj.get("clean_name") or d_obj.get("dept_name") or "")
                d_obj["clean_name"] = clean_d
                dept_no = d_obj.get("dept_no") or ""
                d_obj["dept_name"] = f"({dept_no}) {clean_d}" if dept_no else clean_d

        st.subheader(f"📑 Target Selection for `{active_filename}`")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Fiscal Year (CE/BE)", doc_data.get("budget_year_label"))
        with col_m2:
            total_pages_disp = toc_info.get("total_pages", "Auto")
            st.metric("Total Document Pages", f"{total_pages_disp} pages")

        st.markdown("---")

        if has_toc:
            st.markdown("#### 🏛️ Table of Contents (`สารบัญ`) — Target Hierarchy Checklist")
            st.caption(
                f"✨ **TOC Offset:** `Book Page 1 → PDF Page {1 + toc_info['offset']}` (TOC ends on PDF Page `{toc_info['offset']}`). "
                f"Tick a **Ministry** to select all its departments and overview. Or tick individual **Departments** / **Overview**."
            )

            # Fast synchronous callbacks for parent-child checkbox synchronization
            def _on_min_toggle(mk, sks):
                target_val = st.session_state[mk]
                for sk in sks:
                    st.session_state[sk] = target_val

            def _on_sub_toggle(mk, sks):
                st.session_state[mk] = all(st.session_state.get(sk, False) for sk in sks)

            selected_targets = []

            for m_idx, m_obj in enumerate(toc_info["ministries"]):
                m_name = toc_scanner._clean_toc_entity_name(m_obj.get("ministry_name", ""))
                m_ceil = float(m_obj.get("official_ceiling_m", 0.0))
                depts = m_obj.get("departments", [])

                m_key = f"wz_min_{active_filename}_{m_idx}"
                ov_key = f"wz_overview_{active_filename}_{m_idx}"
                dept_keys = [f"wz_dept_{active_filename}_{m_idx}_{di}" for di in range(len(depts))]
                sub_keys = [ov_key] + dept_keys

                # Initialize states in session_state if not present
                if m_key not in st.session_state:
                    st.session_state[m_key] = False
                if ov_key not in st.session_state:
                    st.session_state[ov_key] = False
                for dk in dept_keys:
                    if dk not in st.session_state:
                        st.session_state[dk] = False

                st.markdown("<div style='margin-top: 14px;'></div>", unsafe_allow_html=True)

                # Parent Ministry Checkbox
                st.checkbox(
                    f"🏛️ **{m_name}** — Official Ceiling: **฿{m_ceil:,.2f}M** "
                    f"*(Book p.{m_obj['book_start']}–{m_obj['book_end']} → PDF p.{m_obj['pdf_start']}–{m_obj['pdf_end']})*",
                    key=m_key,
                    on_change=_on_min_toggle,
                    args=(m_key, sub_keys),
                    help="Checking this selects everything under this Ministry. Unchecking deselects all under it."
                )

                # Indented Ministry Overview Checkbox
                ov_indent, ov_box = st.columns([0.05, 0.95])
                with ov_box:
                    ov_checked = st.checkbox(
                        f"📊 `ภาพรวมระดับกระทรวง` [Ministry Topline Overview Only — PDF p.{m_obj['overview_pdf_start']}–{m_obj['overview_pdf_end']}] "
                        f"— ฿{m_ceil:,.2f}M summary tables",
                        key=ov_key,
                        on_change=_on_sub_toggle,
                        args=(m_key, sub_keys),
                    )
                    if ov_checked:
                        selected_targets.append({
                            "dept_no": "0",
                            "dept_name": f"{m_name} (ภาพรวมกระทรวง)",
                            "clean_name": m_name,
                            "ministry_name": m_name,
                            "is_overview": True,
                            "book_start": m_obj["book_start"],
                            "book_end": m_obj["book_end"],
                            "pdf_start": m_obj["overview_pdf_start"],
                            "pdf_end": m_obj["overview_pdf_end"],
                            "sec6_pdf": m_obj["overview_pdf_start"],
                            "sec7_pdf": m_obj["overview_pdf_start"],
                            "official_ceiling_m": m_ceil,
                            "already_in_db": False,
                        })

                # Indented Department Checkboxes
                if depts:
                    for d_idx, d_obj in enumerate(depts):
                        d_key = dept_keys[d_idx]
                        clean_dname = toc_scanner._clean_toc_entity_name(d_obj.get("clean_name") or d_obj.get("dept_name") or "")
                        dept_no = d_obj.get("dept_no") or str(d_idx + 1)
                        dept_display_name = f"({dept_no}) {clean_dname}"

                        status_val = d_obj.get("status")
                        if status_val == "unfinished":
                            status_badge = (
                                f" — ⚠️ **Partially Scanned** (p.{d_obj.get('db_min_page')}–{d_obj.get('db_max_page')}/{d_obj['pdf_end']} | {d_obj['db_rows']} items) "
                                f"👉 *Will resume from PDF Page {d_obj.get('resume_page')}*"
                            )
                        elif status_val == "completed" or d_obj.get("already_in_db"):
                            status_badge = f" — ✅ *Already in DB ({d_obj['db_rows']} items | ฿{d_obj['db_budget_m']:,.2f}M) — Will auto-skip*"
                        else:
                            status_badge = " — 🆕 *Not yet scanned*"

                        indent_col, item_col = st.columns([0.05, 0.95])
                        with item_col:
                            d_checked = st.checkbox(
                                f"`{dept_display_name}` — Ceiling: **฿{d_obj['official_ceiling_m']:,.2f}M** "
                                f"*(Book p.{d_obj['book_start']}–{d_obj['book_end']} | Budget Tables PDF p.{d_obj['sec6_pdf']}–{d_obj['pdf_end']})*"
                                f"{status_badge}",
                                key=d_key,
                                on_change=_on_sub_toggle,
                                args=(m_key, sub_keys),
                            )
                            if d_checked:
                                d_copy = dict(d_obj)
                                d_copy["clean_name"] = clean_dname
                                d_copy["dept_name"] = dept_display_name
                                d_copy["ministry_name"] = m_name
                                selected_targets.append(d_copy)
                else:
                    if st.session_state.get(m_key, False):
                        selected_targets.append({
                            "dept_no": "0",
                            "dept_name": m_name,
                            "clean_name": m_name,
                            "ministry_name": m_name,
                            "book_start": m_obj["book_start"],
                            "book_end": m_obj["book_end"],
                            "pdf_start": m_obj["pdf_start"],
                            "pdf_end": m_obj["pdf_end"],
                            "sec6_pdf": m_obj["pdf_start"],
                            "sec7_pdf": m_obj["pdf_start"],
                            "official_ceiling_m": m_ceil,
                            "already_in_db": False,
                        })

            force_rescan = st.checkbox(
                "🔄 Force Re-Scan / Overwrite departments that are already in the database (leave unticked to automatically skip already-scanned departments)",
                value=False,
                key=f"wz_force_rescan_{active_filename}",
            )

            effective_targets = [t for t in selected_targets if force_rescan or not t.get("already_in_db")]
            skipped_targets = [t for t in selected_targets if not force_rescan and t.get("already_in_db")]
            selected_ceiling_m = sum(float(t.get("official_ceiling_m") or 0) for t in selected_targets)
            effective_pages = sum(max(1, int(t["pdf_end"]) - int(t.get("sec6_pdf") or t["pdf_start"]) + 1) for t in effective_targets)

            st.info(
                f"🎯 **Selection Summary:** `{len(selected_targets)}` department(s) ticked "
                f"(Official Ceiling: **฿{selected_ceiling_m:,.2f}M**)  |  "
                f"▶️ **To Scan Now:** `{len(effective_targets)}` department(s) (`{effective_pages}` budget pages)  |  "
                f"⏭️ **Auto-Skipped (Already in DB):** `{len(skipped_targets)}` department(s)"
            )
            detected_ministry = ", ".join(dict.fromkeys(t["ministry_name"] for t in selected_targets)) if selected_targets else (doc_data.get("ministry") or "Multi-Ministry")
        else:
            st.info("ℹ️ No multi-ministry Table of Contents was detected in this document. Proceeding with full document scanning.")
            selected_targets = None
            force_rescan = False
            detected_ministry = doc_data.get("ministry") or "General Plan"
            if not detected_ministry:
                detected_ministry = st.selectbox("Select Ministry / Agency", options=THAI_SOCIAL_MINISTRIES, index=0)

        st.markdown("<br>", unsafe_allow_html=True)
        nav_col1, nav_col2 = st.columns([1, 2])
        with nav_col1:
            if st.button("⬅️ Back to Step 1 (Change File)", key="wz_btn_back"):
                st.session_state.wizard_step = 1
                st.rerun()

        with nav_col2:
            start_btn_label = f"🚀 Confirm & Start Processing ({len(effective_targets) if has_toc else 'Full'} Targets) ➔"
            if st.button(start_btn_label, type="primary", key="wz_btn_step2_start"):
                if has_toc and not selected_targets:
                    st.error("⚠️ Please tick at least one Ministry or Department in the checklist before proceeding.")
                else:
                    # Guardrail: Prevent double-counting if user selected both Department line items AND Ministry Overview summary
                    has_depts = any(not t.get("is_overview") for t in selected_targets)
                    has_ov = any(t.get("is_overview") for t in selected_targets)
                    final_targets = selected_targets
                    if has_depts and has_ov:
                        # Automatically drop overview summary rows to prevent double-counting ceiling
                        final_targets = [t for t in selected_targets if not t.get("is_overview")]

                    effective_now = [t for t in final_targets if force_rescan or not t.get("already_in_db")] if has_toc else [True]
                    if has_toc and not effective_now:
                        st.warning("ℹ️ All selected departments are already in the database! Tick **'🔄 Force Re-Scan / Overwrite'** if you want to re-scan them.")
                    else:
                        st.session_state.upload_meta = {
                            "budget_year": doc_data["budget_year"],
                            "budget_year_label": doc_data["budget_year_label"],
                            "ministry": detected_ministry,
                            "doc_type": doc_data["doc_type"],
                            "chunk_size": doc_data["chunk_size"],
                            "filename": active_filename,
                            "local_path": active_pdf_path,
                            "is_resume": doc_data.get("is_resume", False),
                            "has_toc": has_toc,
                            "selected_targets": final_targets,
                            "official_ceiling_m": doc_data.get("official_ceiling_m") or sum(float(m.get("official_ceiling_m", 0)) for m in toc_info.get("ministries", [])),
                            "force_rescan": force_rescan,
                        }
                        st.session_state.wizard_step = 3
                        st.session_state.processing = True
                        st.rerun()

    # =========================================================================
    # STEP 3: Processing Selected Items with Timer, Halt & Live Indicators
    # =========================================================================
    elif wizard_step == 3:
        meta = st.session_state.get("upload_meta", {})
        active_filename = meta.get("filename", "Unknown")

        # Determine thread running status before rendering lock banner
        cur_thread = st.session_state.get("pipeline_thread")
        is_still_running = cur_thread is None or cur_thread.is_alive()

        if is_still_running:
            st.info("🔒 **Pipeline is running and locked.** Further clicking is blocked until processing completes or is safely halted.")
        else:
            st.success("🎉 **Extraction & Classification Completed!** You can review the summary results below.")

        col_inf1, col_inf2, col_inf3 = st.columns(3)
        with col_inf1:
            st.metric("Document", active_filename)
        with col_inf2:
            st.metric("Fiscal Year (CE/BE)", meta.get("budget_year_label", meta.get("budget_year")))
        with col_inf3:
            targets_count = len(meta.get("selected_targets", [])) if meta.get("has_toc") and meta.get("selected_targets") else "Full Doc"
            st.metric("Targets", f"{targets_count} Target(s)")

        stop_button_placeholder = st.empty()
        timer_placeholder = st.empty()

        if is_still_running and stop_button_placeholder.button("🛑 Stop Processing Early (Safe Halt)", key="wz_btn_halt"):
            st.session_state.stop_requested = True
            st.toast("Stop requested! Will halt after current chunk completes...")

        import threading

        class PipelineThread(threading.Thread):
            def __init__(self, file_path, budget_year, department, doc_type, chunk_size, selected_targets=None, force_rescan=False):
                super().__init__()
                self.file_path = file_path
                self.budget_year = budget_year
                self.department = department
                self.doc_type = doc_type
                self.chunk_size = chunk_size
                self.selected_targets = selected_targets
                self.force_rescan = force_rescan
                self.exception = None
                self.success = False
                self.stop_event = threading.Event()

            def run(self):
                try:
                    process_file(
                        self.file_path,
                        budget_year=self.budget_year,
                        department=self.department,
                        doc_type=self.doc_type,
                        chunk_size=self.chunk_size,
                        stop_event=self.stop_event,
                        selected_targets=self.selected_targets,
                        force_rescan=self.force_rescan,
                    )
                    self.success = True
                except Exception as e:
                    self.exception = e

        if "pipeline_thread" not in st.session_state:
            tmp_path = meta.get("local_path")
            by_meta = meta.get('budget_year')
            st.session_state.pipeline_thread = PipelineThread(
                file_path=tmp_path,
                budget_year=int(by_meta) if by_meta else None,
                department=meta.get('ministry'),
                doc_type=meta.get('doc_type'),
                chunk_size=int(meta.get('chunk_size', 25)),
                selected_targets=meta.get("selected_targets"),
                force_rescan=bool(meta.get("force_rescan", False)),
            )
            st.session_state.start_time = time.time()
            st.session_state.stop_requested = False
            st.session_state.tmp_path = tmp_path
            st.session_state.pipeline_thread.start()

        pipeline_thread = st.session_state.pipeline_thread

        if pipeline_thread.is_alive():
            if st.session_state.get("stop_requested"):
                pipeline_thread.stop_event.set()
                timer_placeholder.warning("⏳ Halting... Please wait for current chunk to finish saving to database.")
            else:
                # Client-side JavaScript live timer (runs directly in the browser at 1000ms with zero Python overhead or DOM flickering)
                start_epoch = int(st.session_state.get("start_time", time.time()))
                timer_html = f"""
                <div style="background-color: #F0F9FF; border: 1px solid #BAE6FD; border-left: 5px solid #0284C7; padding: 14px 18px; border-radius: 6px; margin: 12px 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;">
                    <div style="display: flex; align-items: center; justify-content: space-between;">
                        <span style="font-size: 1.05rem; color: #0369A1; font-weight: 600;">
                            ⏳ Pipeline Processing Time: <span id="js-live-timer" style="font-family: monospace; font-size: 1.25rem; font-weight: bold; color: #0284C7; background: #E0F2FE; padding: 2px 8px; border-radius: 4px;">00m:00s</span>
                        </span>
                        <span style="font-size: 0.85rem; color: #0284C7; background: #FFFFFF; border: 1px solid #BAE6FD; padding: 3px 10px; border-radius: 12px; display: inline-flex; align-items: center; gap: 6px;">
                            <span style="width: 8px; height: 8px; background: #0284C7; border-radius: 50%; display: inline-block; animation: pulse 1.5s infinite;"></span>
                            Live Background Thread
                        </span>
                    </div>
                    <p style="margin: 6px 0 0 0; font-size: 0.86rem; color: #0369A1;">
                        <em>Fast pre-check is automatically skipping non-budget, KPI, MTEF, and Section 8 pages.</em>
                    </p>
                </div>
                <style>
                    @keyframes pulse {{
                        0% {{ transform: scale(0.95); opacity: 0.7; }}
                        50% {{ transform: scale(1.2); opacity: 1; }}
                        100% {{ transform: scale(0.95); opacity: 0.7; }}
                    }}
                </style>
                <script>
                    (function() {{
                        const startTime = {start_epoch} * 1000;
                        function updateTimer() {{
                            const now = Date.now();
                            const diff = Math.max(0, Math.floor((now - startTime) / 1000));
                            const hrs = Math.floor(diff / 3600);
                            const mins = Math.floor((diff % 3600) / 60);
                            const secs = diff % 60;
                            const el = document.getElementById("js-live-timer");
                            if (el) {{
                                if (hrs > 0) {{
                                    el.innerText = String(hrs).padStart(2, '0') + "h:" + String(mins).padStart(2, '0') + "m:" + String(secs).padStart(2, '0') + "s";
                                }} else {{
                                    el.innerText = String(mins).padStart(2, '0') + "m:" + String(secs).padStart(2, '0') + "s";
                                }}
                            }}
                        }}
                        updateTimer();
                        if (!window._pipelineTimerInterval) {{
                            window._pipelineTimerInterval = setInterval(updateTimer, 1000);
                        }}
                    }})();
                </script>
                """
                timer_placeholder.markdown(timer_html, unsafe_allow_html=True)

            from streamlit_autorefresh import st_autorefresh
            # Gentle background health poll (5000ms) to check if the thread finished without thrashing the DOM every second
            st_autorefresh(interval=5000, key="wz_timer_refresh")
        else:
            timer_placeholder.empty()
            stop_button_placeholder.empty()

            if pipeline_thread.success:
                end_time = time.time()
                elapsed = int(end_time - st.session_state.start_time)
                mins, secs = divmod(elapsed, 60)
                hours, mins = divmod(mins, 60)
                time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"

                st.cache_data.clear()

                # Query database to show instant extraction insights & metrics
                db = SessionLocal()
                total_items = 0
                child_cnt = 0
                total_child_baht = 0.0
                pending_cnt = 0
                child_rows = []
                try:
                    doc = db.query(RawDocument).filter(RawDocument.filename == active_filename).order_by(RawDocument.id.desc()).first()
                    if not doc:
                        doc = db.query(RawDocument).order_by(RawDocument.id.desc()).first()
                    if doc:
                        items = db.query(BudgetLineItem).filter(BudgetLineItem.document_id == doc.id).all()
                        total_items = len(items)
                        child_items = [it for it in items if it.pf4c_pillar and it.pf4c_pillar != 'Non-Child']
                        child_cnt = len(child_items)
                        total_child_baht = sum(float(it.budget_amount or 0) * float(it.child_weight or 1.0) for it in child_items)
                        pending_cnt = db.query(PendingReview).filter(PendingReview.document_id == doc.id).count()

                        for it in child_items:
                            child_rows.append({
                                "Project / Plan Name": it.project_name or "-",
                                "PF4C Category": it.pf4c_pillar,
                                "Amount (฿M)": round(float(it.budget_amount or 0) / 1e6, 2),
                                "Weight": f"{round(float(it.child_weight or 1.0) * 100)}%",
                                "Weighted (฿M)": round(float(it.budget_amount or 0) * float(it.child_weight or 1.0) / 1e6, 2),
                                "Relevance": it.relevance_tier or "Direct",
                                "Confidence": f"{round(float(it.similarity_confidence or 0.9) * 100)}%"
                            })
                except Exception as db_err:
                    print(f"Error fetching extraction summary: {db_err}")
                finally:
                    db.close()

                st.success(f"✅ **Extraction & Ingestion Pipeline finished successfully in {time_str}!**")

                # Results Summary Cards
                res_c1, res_c2, res_c3, res_c4 = st.columns(4)
                with res_c1:
                    st.metric("📋 Total Items Parsed", f"{total_items:,} rows")
                with res_c2:
                    st.metric("🧒 Child Budget Tagged", f"{child_cnt:,} items")
                with res_c3:
                    st.metric("💰 Total Child Budget", f"฿{total_child_baht / 1e6:,.2f}M")
                with res_c4:
                    st.metric("⚖️ Pending HITL Review", f"{pending_cnt:,} items")

                if child_rows:
                    st.markdown("#### 👶 Extracted Child Budget Line Items Preview")
                    df_preview = pd.DataFrame(child_rows)
                    st.dataframe(df_preview, use_container_width=True, height=280)

                st.markdown(
                    """
                    <div style="background-color: #E8F5E9; border-left: 5px solid #2E7D32; padding: 14px 18px; border-radius: 6px; margin: 15px 0;">
                        <h4 style="margin: 0 0 6px 0; color: #1B5E20; font-size: 1.05rem;">📊 Data is ready for analysis!</h4>
                        <span style="color: #2E7D32; font-size: 0.95rem;">
                            Head over to <strong>📈 Tab 1 (PF4C Child Budget Dashboard)</strong> to explore multi-year trends, ministry comparisons, and Excel downloads.<br>
                            If you have borderline items, you can review and approve them in <strong>⚖️ Tab 2 (Human-in-the-Loop Review)</strong>.
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button("➕ Ingest / Scan Another Document", type="primary", key="wz_btn_another"):
                    for key in ["processing", "upload_meta", "uploaded_file", "wizard_doc_data", "wizard_step", "pipeline_thread", "start_time", "stop_requested", "tmp_path"]:
                        st.session_state.pop(key, None)
                    st.rerun()
            else:
                if st.session_state.get("stop_requested"):
                    st.warning("⚠️ Processing stopped early. Your progress is saved in the checkpoint manifest.")
                else:
                    st.error(f"Pipeline failed: {str(pipeline_thread.exception)}")
                st.info("💡 Progress up to the last completed chunk is safely saved. Click **Resume** or reset below.")

                btn_c1, btn_c2 = st.columns([1, 1])
                with btn_c1:
                    if st.button("▶️ Resume from Checkpoint", type="primary", key="wz_btn_resume"):
                        st.session_state.pop("pipeline_thread", None)
                        st.session_state.pop("stop_requested", None)
                        st.rerun()
                with btn_c2:
                    if st.button("❌ Reset / Choose Different Document", key="wz_btn_reset"):
                        for key in ["processing", "upload_meta", "uploaded_file", "wizard_doc_data", "wizard_step", "pipeline_thread", "start_time", "stop_requested", "tmp_path"]:
                            st.session_state.pop(key, None)
                        st.session_state.wizard_step = 1
                        st.rerun()


with tab0:
    render_ingest_tab()

if "show_mock_data" not in st.session_state:
    st.session_state.show_mock_data = os.getenv("SHOW_MOCK_DATA", "true").lower() == "true"

with tab2:
    df_real = get_budget_data()
    cat_weights = {c["name"]: (c["relevance_tier"], c["default_weight"]) for c in get_pf4c_categories_from_db()}

    top_bar1, top_bar2 = st.columns([2.5, 1.5])
    with top_bar1:
        st.subheader("📈 Public Finance for Children (PF4C) Executive Dashboard")
    with top_bar2:
        if st.session_state.show_mock_data:
            st.caption("🧪 **Mock Demo Data is ON** (Rows marked `[MOCK]` / `🧪 Mock Demo` — toggle in **⚙️ Settings**)")
        else:
            st.caption("📄 **Real Extracted PDF Data Only** (Mock data hidden in **⚙️ Settings**)")

    use_mock_demo = st.session_state.show_mock_data
    df_mock = get_mock_pf4c_demo_dataframe(cat_weights) if use_mock_demo else pd.DataFrame()
    if not df_real.empty and not df_mock.empty:
        df_all = pd.concat([df_real, df_mock], ignore_index=True)
    elif not df_real.empty:
        df_all = df_real
    else:
        df_all = df_mock

    if df_all.empty:
        st.warning("No budget data available. Upload a budget PDF or enable 'Show Mock Demo Data' inside the ⚙️ Settings tab.")
    else:
        non_summary_df = df_all[(~df_all["Is Summary Row"]) & (df_all["Budget Amount"] > 0)].copy()
        if non_summary_df.empty:
            non_summary_df = df_all[df_all["Budget Amount"] > 0].copy()

        # Global Filter Bar
        fcol1, fcol2, fcol3, fcol4 = st.columns([1.1, 1.3, 1.5, 1.1])
        with fcol1:
            years = sorted(non_summary_df["Fiscal Year"].dropna().unique().tolist(), reverse=True)
            selected_years = st.multiselect("Fiscal Year (BE)", options=years, default=[years[0]] if years else [])
        with fcol2:
            ministries = sorted(non_summary_df["Ministry"].dropna().unique().tolist())
            selected_ministries = st.multiselect("Ministries Included", options=ministries, default=ministries)
        with fcol3:
            all_pillars = sorted(list(set(non_summary_df["PF4C Category"].unique().tolist()) | set(c for c in non_summary_df["Secondary Category"].unique().tolist() if c != "-")))
            selected_pillars = st.multiselect("PF4C Categories", options=all_pillars, default=all_pillars)
        with fcol4:
            include_secondary_in_filter = st.checkbox("Match Secondary Tag", value=True)
            metric_mode = st.selectbox("Primary Metric", ["Weighted Child Budget (Million Baht)", "Budget (Million Baht)"], index=0)

        base_df = non_summary_df[
            (non_summary_df["Fiscal Year"].isin(selected_years)) &
            (non_summary_df["Ministry"].isin(selected_ministries))
        ].copy()

        if include_secondary_in_filter:
            filtered_df = base_df[
                (base_df["PF4C Category"].isin(selected_pillars)) |
                (base_df["Secondary Category"].isin(selected_pillars))
            ].copy()
        else:
            filtered_df = base_df[base_df["PF4C Category"].isin(selected_pillars)].copy()

        # Pinned Executive KPI Scorecards
        total_budget_m = base_df["Budget (Million Baht)"].sum()
        child_items_df = filtered_df[filtered_df["Relevance Tier"].isin(["Direct", "Indirect"])]
        direct_df = filtered_df[filtered_df["Relevance Tier"] == "Direct"]
        indirect_df = filtered_df[filtered_df["Relevance Tier"] == "Indirect"]

        gross_child_m = child_items_df["Budget (Million Baht)"].sum()
        weighted_child_m = child_items_df["Weighted Child Budget (Million Baht)"].sum()
        direct_m = direct_df["Budget (Million Baht)"].sum()
        indirect_gross_m = indirect_df["Budget (Million Baht)"].sum()
        indirect_weighted_m = indirect_df["Weighted Child Budget (Million Baht)"].sum()

        gross_pct = (gross_child_m / total_budget_m * 100) if total_budget_m > 0 else 0.0
        weighted_pct = (weighted_child_m / total_budget_m * 100) if total_budget_m > 0 else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Analyzed Budget", f"฿{total_budget_m:,.2f}M", f"{len(base_df)} programmes across {base_df['Ministry'].nunique()} ministries")
        k2.metric("Gross Child-Related Budget", f"฿{gross_child_m:,.2f}M", f"{gross_pct:.1f}% of total (Direct + Partial)")
        k3.metric("Weighted Child Investment (PF4C)", f"฿{weighted_child_m:,.2f}M", f"{weighted_pct:.1f}% of total (Weight-adjusted)")
        k4.metric("Direct vs. Partial (Weighted)", f"฿{direct_m:,.2f}M Direct", f"฿{indirect_weighted_m:,.2f}M Partial (from ฿{indirect_gross_m:,.1f}M gross)")

        # 4 Dedicated Sub-Tabs inside the Dashboard
        sub_all, sub_ministry, sub_yoy, sub_table = st.tabs([
            "🌐 All Ministries Overview",
            "🏛️ Single Ministry Deep-Dive",
            "📅 Year-over-Year (YoY) Comparison",
            "📋 Line-Item Explorer & Export"
        ])

        # --- SUB-TAB 1: ALL MINISTRIES OVERVIEW ---
        with sub_all:
            c_left, c_right = st.columns([1.2, 1])
            with c_left:
                h_col1, h_col2 = st.columns([1.5, 1])
                with h_col1:
                    st.markdown("#### Child Investment Hierarchy")
                with h_col2:
                    chart_type = st.radio("Chart Style", ["Treemap", "Sunburst"], horizontal=True, label_visibility="collapsed")

                chart_df = filtered_df[filtered_df[metric_mode] > 0].copy()
                if chart_df.empty:
                    st.info("No items with non-zero values for the selected metric. Switch Primary Metric to 'Budget (Million Baht)' to include Unrelated items.")
                else:
                    chart_df["Short Project"] = chart_df["Project / Plan Name"].astype(str).str.slice(0, 50)
                    if chart_type == "Treemap":
                        fig_hier = px.treemap(
                            chart_df,
                            path=["Relevance Tier", "PF4C Category", "Ministry", "Short Project"],
                            values=metric_mode,
                            color="Relevance Tier",
                            color_discrete_map=UNICEF_COLORS,
                        )
                    else:
                        fig_hier = px.sunburst(
                            chart_df,
                            path=["Relevance Tier", "PF4C Category", "Ministry"],
                            values=metric_mode,
                            color="Relevance Tier",
                            color_discrete_map=UNICEF_COLORS,
                        )
                    fig_hier.update_layout(
                        separators=".,",
                        margin=dict(t=15, l=10, r=10, b=10),
                        height=440,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF"
                    )
                    st.plotly_chart(fig_hier, width="stretch")

            with c_right:
                st.markdown("#### Investment by PF4C Category (Gross vs. Weighted)")
                cat_summary = (
                    filtered_df[filtered_df["PF4C Category"] != "Non-Child"]
                    .groupby("PF4C Category", as_index=False)[["Budget (Million Baht)", "Weighted Child Budget (Million Baht)"]]
                    .sum()
                    .sort_values("Weighted Child Budget (Million Baht)", ascending=True)
                )
                if cat_summary.empty:
                    st.info("No child-tagged categories in the current selection.")
                else:
                    cat_melted = cat_summary.melt(
                        id_vars=["PF4C Category"],
                        value_vars=["Budget (Million Baht)", "Weighted Child Budget (Million Baht)"],
                        var_name="Metric",
                        value_name="Million Baht"
                    )
                    fig_bar = px.bar(
                        cat_melted,
                        x="Million Baht",
                        y="PF4C Category",
                        color="Metric",
                        barmode="group",
                        orientation="h",
                        text_auto=",.2f",
                        color_discrete_map={
                            "Budget (Million Baht)": "#98DFF9",
                            "Weighted Child Budget (Million Baht)": "#2653B9"
                        }
                    )
                    fig_bar.update_layout(
                        separators=".,",
                        xaxis=dict(tickformat=",.0f"),
                        margin=dict(t=15, l=10, r=10, b=10),
                        height=440,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF",
                        legend=dict(orientation="h", y=1.1, title=None)
                    )
                    st.plotly_chart(fig_bar, width="stretch")

            st.markdown("#### Ministry Comparison: Direct vs. Indirect Child Allocation")
            min_summary = (
                filtered_df.groupby(["Ministry", "Relevance Tier"], as_index=False)[metric_mode].sum()
            )
            if not min_summary.empty:
                fig_min = px.bar(
                    min_summary,
                    x=metric_mode,
                    y="Ministry",
                    color="Relevance Tier",
                    orientation="h",
                    barmode="stack",
                    text_auto=",.2f",
                    color_discrete_map=UNICEF_COLORS
                )
                fig_min.update_layout(
                    separators=".,",
                    xaxis=dict(tickformat=",.0f"),
                    margin=dict(t=15, l=10, r=10, b=10),
                    height=320,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF"
                )
                st.plotly_chart(fig_min, width="stretch")

        # --- SUB-TAB 2: SINGLE MINISTRY DEEP-DIVE ---
        with sub_ministry:
            avail_ministries = sorted(non_summary_df["Ministry"].dropna().unique().tolist())
            m_col1, m_col2 = st.columns([2, 1])
            with m_col1:
                focus_ministry = st.selectbox("Select Ministry to Inspect in Detail", options=avail_ministries)
            with m_col2:
                focus_years = st.multiselect("Fiscal Year(s)", options=years, default=selected_years or ([years[0]] if years else []), key="min_fy")

            min_df = non_summary_df[
                (non_summary_df["Ministry"] == focus_ministry) &
                (non_summary_df["Fiscal Year"].isin(focus_years))
            ].copy()

            if min_df.empty:
                st.info("No data for the selected Ministry and Fiscal Year.")
            else:
                m_tot = min_df["Budget (Million Baht)"].sum()
                m_direct = min_df[min_df["Relevance Tier"] == "Direct"]["Budget (Million Baht)"].sum()
                m_indirect_w = min_df[min_df["Relevance Tier"] == "Indirect"]["Weighted Child Budget (Million Baht)"].sum()
                m_weighted_tot = min_df["Weighted Child Budget (Million Baht)"].sum()
                m_share = (m_weighted_tot / m_tot * 100) if m_tot > 0 else 0.0

                # Ceiling Guardrail Check for this Ministry
                official_ceil_m = 27025.8019 if "พัฒนาสังคม" in focus_ministry else 0.0
                if official_ceil_m > 0:
                    diff_m = m_tot - official_ceil_m
                    diff_pct = (diff_m / official_ceil_m) * 100
                    if abs(diff_pct) <= 1.0:
                        st.markdown(
                            f"""
                            <div style="background-color: #F0FDF4; border: 1px solid #BBF7D0; border-left: 5px solid #16A34A; padding: 10px 16px; border-radius: 6px; margin-bottom: 15px; font-size: 0.92rem;">
                                🛡️ <strong>Official Ceiling Match:</strong> Scanned Total (<strong>฿{m_tot:,.2f}M</strong>) reconciles closely with the Official Budget Bureau Ceiling (<strong>฿{official_ceil_m:,.2f}M</strong>) — Variance: <strong>{diff_m:+,.2f}M ({diff_pct:+.2f}%)</strong> ✅
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            f"""
                            <div style="background-color: #FEF2F2; border: 1px solid #FECACA; border-left: 5px solid #DC2626; padding: 10px 16px; border-radius: 6px; margin-bottom: 15px; font-size: 0.92rem;">
                                ⚠️ <strong>Ceiling Discrepancy Notice:</strong> Scanned Total is <strong>฿{m_tot:,.2f}M</strong> while Official Ceiling is <strong>฿{official_ceil_m:,.2f}M</strong> (Variance: <strong>{diff_m:+,.2f}M, {diff_pct:+.2f}%</strong>). Overview summary duplicates or multi-year commitment rows are automatically filtered.
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                mk1, mk2, mk3, mk4 = st.columns(4)
                mk1.metric(f"{focus_ministry} Total", f"฿{m_tot:,.2f}M", f"{len(min_df)} budget line items")
                mk2.metric("Weighted Child Investment", f"฿{m_weighted_tot:,.2f}M", f"{m_share:.1f}% of Ministry budget")
                mk3.metric("Direct Child Programmes", f"฿{m_direct:,.2f}M", "100% attributed to children")
                mk4.metric("Partial / Indirect (Weighted)", f"฿{m_indirect_w:,.2f}M", "Family & community support")

                chart_ver = st.session_state.get("ministry_chart_ver", 0)

                mc1, mc2 = st.columns(2)
                with mc1:
                    st.markdown("#### Breakdown by PF4C Category")
                    fig_donut = px.pie(
                        min_df,
                        values="Budget (Million Baht)",
                        names="PF4C Category",
                        hole=0.45,
                        color_discrete_sequence=CATEGORY_PALETTE
                    )
                    fig_donut.update_layout(separators=".,", margin=dict(t=15, l=10, r=10, b=10), height=380, paper_bgcolor="#FFFFFF")
                    selected_donut = st.plotly_chart(
                        fig_donut,
                        width="stretch",
                        on_select="rerun",
                        selection_mode="points",
                        key=f"donut_{focus_ministry}_{chart_ver}"
                    )

                with mc2:
                    st.markdown("#### Breakdown by Department / Agency (`หน่วยงาน`)")
                    strat_df = (
                        min_df.groupby(["Department / Agency", "Relevance Tier"], as_index=False)["Budget (Million Baht)"]
                        .sum()
                        .sort_values("Budget (Million Baht)", ascending=True)
                    )
                    fig_strat = px.bar(
                        strat_df,
                        x="Budget (Million Baht)",
                        y="Department / Agency",
                        color="Relevance Tier",
                        category_orders={"Relevance Tier": ["Direct", "Indirect", "Unrelated"]},
                        orientation="h",
                        color_discrete_map=UNICEF_COLORS,
                        text_auto=",.2f"
                    )
                    fig_strat.update_layout(
                        separators=".,",
                        yaxis=dict(title="", tickfont=dict(size=12)),
                        xaxis=dict(title="Budget (Million Baht)", tickformat=",.0f"),
                        margin=dict(t=15, l=10, r=10, b=10),
                        height=380,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF"
                    )
                    selected_strat = st.plotly_chart(
                        fig_strat,
                        width="stretch",
                        on_select="rerun",
                        selection_mode="points",
                        key=f"strat_{focus_ministry}_{chart_ver}"
                    )

                # --- INTERACTIVE CROSS-FILTER LOGIC ---
                filter_dept = None
                filter_tier = None
                filter_cat = None
                active_filter_chips = []

                # 1. Bar Chart Selection: Department & Relevance Tier
                if selected_strat and selected_strat.get("selection", {}).get("points"):
                    pts = selected_strat["selection"]["points"]
                    if pts:
                        pt = pts[0]
                        filter_dept = pt.get("y")
                        curve_idx = pt.get("curve_number")
                        if curve_idx is not None and curve_idx < len(fig_strat.data):
                            filter_tier = fig_strat.data[curve_idx].name
                        
                        if filter_dept:
                            active_filter_chips.append(f"🏢 <strong>{filter_dept}</strong>")
                        if filter_tier:
                            active_filter_chips.append(f"🎯 <strong>{filter_tier}</strong>")

                # 2. Donut Chart Selection: PF4C Category
                if selected_donut and selected_donut.get("selection", {}).get("points"):
                    pts = selected_donut["selection"]["points"]
                    if pts:
                        pt = pts[0]
                        cat_label = pt.get("label")
                        if not cat_label and pt.get("point_index") is not None:
                            p_idx = pt["point_index"]
                            if p_idx < len(fig_donut.data[0].labels):
                                cat_label = fig_donut.data[0].labels[p_idx]
                        if cat_label:
                            filter_cat = cat_label
                            active_filter_chips.append(f"🏷️ <strong>{filter_cat}</strong>")

                # Apply Cross-Filters to Table
                table_df = min_df.copy()
                if filter_dept:
                    table_df = table_df[table_df["Department / Agency"] == filter_dept]
                if filter_tier:
                    table_df = table_df[table_df["Relevance Tier"] == filter_tier]
                if filter_cat:
                    table_df = table_df[table_df["PF4C Category"] == filter_cat]

                is_filtered = bool(filter_dept or filter_tier or filter_cat)

                # Header & Clear Filter Button row
                tbl_c1, tbl_c2 = st.columns([4, 1])
                with tbl_c1:
                    if is_filtered:
                        chips_html = " &nbsp;|&nbsp; ".join(active_filter_chips)
                        st.markdown(
                            f"""
                            <div style="background-color: #EFF6FF; border: 1px solid #BFDBFE; border-left: 4px solid #00AEEF; padding: 8px 14px; border-radius: 6px; margin-bottom: 8px; font-size: 0.95rem;">
                                🔍 <strong>Active Filter:</strong> {chips_html} &nbsp;—&nbsp; <em>{len(table_df):,} line items (฿{table_df['Budget (Million Baht)'].sum():,.2f}M)</em>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(f"#### Top Programmes & Projects in {focus_ministry}")
                        st.caption("💡 *Tip: Click on any bar segment above (e.g. orange Indirect bar) or category donut slice to instantly filter this table.*")

                with tbl_c2:
                    if is_filtered:
                        if st.button("✖️ Clear Filter", key=f"btn_clear_min_filter_{chart_ver}", type="primary", use_container_width=True):
                            st.session_state["ministry_chart_ver"] = chart_ver + 1
                            st.rerun()

                sort_col = "Weighted Child Budget (Million Baht)" if (table_df["Weighted Child Budget (Million Baht)"].sum() > 0) else "Budget (Million Baht)"
                display_cols = [
                    "Source", "Page", "Fiscal Year", "Department / Agency", "Project / Plan Name",
                    "PF4C Category", "Secondary Category", "Relevance Tier", "Child Weight (%)",
                    "Budget (Million Baht)", "Weighted Child Budget (Million Baht)"
                ]
                sorted_df = table_df[display_cols].sort_values(sort_col, ascending=False)
                styled_df = apply_table_tier_styling(sorted_df)

                st.dataframe(
                    styled_df,
                    column_config={
                        "Department / Agency": st.column_config.TextColumn("Department / Agency", width="medium"),
                        "Budget (Million Baht)": st.column_config.NumberColumn("Budget (Million Baht)", format="%,.2f"),
                        "Weighted Child Budget (Million Baht)": st.column_config.NumberColumn("Weighted Child Budget (Million Baht)", format="%,.2f"),
                        "Child Weight (%)": st.column_config.NumberColumn("Child Weight (%)", format="%.0f%%"),
                    },
                    width="stretch"
                )

        # --- SUB-TAB 3: YEAR-OVER-YEAR (YoY) COMPARISON ---
        with sub_yoy:
            all_avail_years = sorted(non_summary_df["Fiscal Year"].dropna().unique().tolist())
            if len(all_avail_years) < 2:
                st.info("Only 1 Fiscal Year is currently in the dataset. Enable '🧪 Show Mock Multi-Ministry & Multi-Year Demo Data' in the ⚙️ Settings tab, or upload another year's PDF to compare Year-over-Year trends!")
            else:
                ycol1, ycol2, ycol3 = st.columns(3)
                with ycol1:
                    curr_fy = st.selectbox("Current / Target Fiscal Year", options=sorted(all_avail_years, reverse=True), index=0)
                with ycol2:
                    prev_options = [y for y in sorted(all_avail_years, reverse=True) if y != curr_fy]
                    prev_fy = st.selectbox("Comparison / Baseline Fiscal Year", options=prev_options, index=0)
                with ycol3:
                    yoy_ministries = st.multiselect("Filter Ministries for YoY", options=ministries, default=selected_ministries, key="yoy_min")

                yoy_df = non_summary_df[non_summary_df["Ministry"].isin(yoy_ministries)].copy()
                df_curr = yoy_df[yoy_df["Fiscal Year"] == curr_fy]
                df_prev = yoy_df[yoy_df["Fiscal Year"] == prev_fy]

                curr_w = df_curr["Weighted Child Budget (Million Baht)"].sum()
                prev_w = df_prev["Weighted Child Budget (Million Baht)"].sum()
                diff_w = curr_w - prev_w
                pct_w = ((curr_w - prev_w) / prev_w * 100) if prev_w > 0 else 0.0

                curr_dir = df_curr[df_curr["Relevance Tier"] == "Direct"]["Budget (Million Baht)"].sum()
                prev_dir = df_prev[df_prev["Relevance Tier"] == "Direct"]["Budget (Million Baht)"].sum()
                pct_dir = ((curr_dir - prev_dir) / prev_dir * 100) if prev_dir > 0 else 0.0

                curr_ind = df_curr[df_curr["Relevance Tier"] == "Indirect"]["Weighted Child Budget (Million Baht)"].sum()
                prev_ind = df_prev[df_prev["Relevance Tier"] == "Indirect"]["Weighted Child Budget (Million Baht)"].sum()
                pct_ind = ((curr_ind - prev_ind) / prev_ind * 100) if prev_ind > 0 else 0.0

                yk1, yk2, yk3 = st.columns(3)
                yk1.metric(f"Weighted Child Budget ({curr_fy} vs {prev_fy})", f"฿{curr_w:,.2f}M", f"{diff_w:+,.2f}M ({pct_w:+.1f}% YoY)")
                yk2.metric(f"Direct Child Investment ({curr_fy} vs {prev_fy})", f"฿{curr_dir:,.2f}M", f"{curr_dir - prev_dir:+,.2f}M ({pct_dir:+.1f}% YoY)")
                yk3.metric(f"Partial/Indirect Weighted ({curr_fy} vs {prev_fy})", f"฿{curr_ind:,.2f}M", f"{curr_ind - prev_ind:+,.2f}M ({pct_ind:+.1f}% YoY)")

                yc1, yc2 = st.columns(2)
                with yc1:
                    st.markdown(f"#### Category Shift: FY {prev_fy} vs. FY {curr_fy}")
                    pair_df = (
                        yoy_df[yoy_df["Fiscal Year"].isin([prev_fy, curr_fy]) & (yoy_df["PF4C Category"] != "Non-Child")]
                        .groupby(["PF4C Category", "Fiscal Year"], as_index=False)["Weighted Child Budget (Million Baht)"]
                        .sum()
                    )
                    pair_df["Fiscal Year"] = pair_df["Fiscal Year"].astype(str)
                    fig_yoy_bar = px.bar(
                        pair_df,
                        x="Weighted Child Budget (Million Baht)",
                        y="PF4C Category",
                        color="Fiscal Year",
                        barmode="group",
                        orientation="h",
                        text_auto=",.2f",
                        color_discrete_sequence=["#2653B9", "#00AEEF"]
                    )
                    fig_yoy_bar.update_layout(
                        separators=".,",
                        xaxis=dict(tickformat=",.0f"),
                        margin=dict(t=15, l=10, r=10, b=10),
                        height=390,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF"
                    )
                    st.plotly_chart(fig_yoy_bar, width="stretch")

                with yc2:
                    st.markdown("#### Multi-Year Child Investment Trend by Category")
                    trend_df = (
                        yoy_df[yoy_df["PF4C Category"] != "Non-Child"]
                        .groupby(["Fiscal Year", "PF4C Category"], as_index=False)["Weighted Child Budget (Million Baht)"]
                        .sum()
                    )
                    trend_df["Fiscal Year"] = trend_df["Fiscal Year"].astype(str)
                    fig_trend = px.line(
                        trend_df,
                        x="Fiscal Year",
                        y="Weighted Child Budget (Million Baht)",
                        color="PF4C Category",
                        markers=True,
                        color_discrete_sequence=CATEGORY_PALETTE
                    )
                    fig_trend.update_layout(
                        separators=".,",
                        yaxis=dict(tickformat=",.0f"),
                        margin=dict(t=15, l=10, r=10, b=10),
                        height=390,
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#FFFFFF"
                    )
                    st.plotly_chart(fig_trend, width="stretch")

                st.markdown(f"#### Year-over-Year Category Variance Table (FY {prev_fy} → FY {curr_fy})")
                piv = pair_df.pivot(index="PF4C Category", columns="Fiscal Year", values="Weighted Child Budget (Million Baht)").fillna(0.0).reset_index()
                c_prev_col, c_curr_col = str(prev_fy), str(curr_fy)
                if c_prev_col in piv.columns and c_curr_col in piv.columns:
                    piv["YoY Change (M Baht)"] = (piv[c_curr_col] - piv[c_prev_col]).round(2)
                    piv["YoY Growth (%)"] = piv.apply(lambda r: round((r[c_curr_col] - r[c_prev_col]) / r[c_prev_col] * 100, 1) if r[c_prev_col] > 0 else 0.0, axis=1)
                st.dataframe(piv, width="stretch")

        # --- SUB-TAB 4: LINE-ITEM EXPLORER & EXPORT ---
        with sub_table:
            st.markdown("#### Structured Budget Line Items")
            text_filter = st.text_input("🔎 Filter by keyword in Project or Strategic Plan", placeholder="Type e.g. ค้ามนุษย์, เด็กแรกเกิด, ความยากจน...")
            table_df = filtered_df.copy()
            if text_filter.strip():
                kw = text_filter.strip().lower()
                table_df = table_df[
                    table_df["Project / Plan Name"].astype(str).str.lower().str.contains(kw) |
                    table_df["Strategic Plan"].astype(str).str.lower().str.contains(kw)
                ]

            display_cols = [
                "Source", "Page", "Fiscal Year", "Ministry", "Strategic Plan", "Project / Plan Name",
                "PF4C Category", "Secondary Category", "Relevance Tier", "Child Weight (%)",
                "Raw Amount", "Unit", "Budget (Million Baht)", "Weighted Child Budget (Million Baht)", "Verified"
            ]
            styled_line_df = apply_table_tier_styling(table_df[display_cols])
            st.dataframe(
                styled_line_df,
                column_config={
                    "Raw Amount": st.column_config.NumberColumn("Raw Amount", format="%,.2f"),
                    "Budget (Million Baht)": st.column_config.NumberColumn("Budget (Million Baht)", format="%,.2f"),
                    "Weighted Child Budget (Million Baht)": st.column_config.NumberColumn("Weighted Child Budget (Million Baht)", format="%,.2f"),
                    "Child Weight (%)": st.column_config.NumberColumn("Child Weight (%)", format="%.0f%%"),
                },
                width="stretch"
            )

            csv_bytes = table_df[display_cols].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 Download Filtered Budget Data (CSV / Excel UTF-8)",
                data=csv_bytes,
                file_name="unicef_pf4c_child_budget_export.csv",
                mime="text/csv"
            )

with tab_weights:
    st.header("⚖️ PF4C Category & Child Weight Manager")
    st.write("Programme specialists can add, edit, or remove child budget categories, relevance tiers (**Direct** vs. **Indirect / Partial**), default attribution weights (`%`), and Thai/English matching keywords.")

    categories = get_pf4c_categories_from_db(active_only=False)

    for cat in categories:
        with st.expander(f"🏷️ **{cat['name']}** — Tier: `{cat['relevance_tier']}` | Weight: `{cat['default_weight']*100:.0f}%`", expanded=False):
            with st.form(f"cat_form_{cat['id']}"):
                c1, c2, c3 = st.columns([1.5, 1, 1])
                with c1:
                    edit_name = st.text_input("Category Name", value=cat["name"], key=f"cname_{cat['id']}")
                with c2:
                    tier_idx = 0 if cat["relevance_tier"] == "Direct" else 1
                    edit_tier = st.selectbox("Relevance Tier", ["Direct", "Indirect"], index=tier_idx, key=f"ctier_{cat['id']}")
                with c3:
                    edit_weight_pct = st.slider("Attribution Weight (%)", min_value=0, max_value=100, value=int(round(cat["default_weight"] * 100)), step=5, key=f"cweight_{cat['id']}")

                edit_keywords = st.text_area("Matching Keywords & Concepts (Thai / English)", value=cat["keywords"], height=80, key=f"ckw_{cat['id']}")
                edit_active = st.checkbox("Active Category", value=cat["is_active"], key=f"cact_{cat['id']}")

                bcol1, bcol2 = st.columns([1, 1])
                with bcol1:
                    save_cat = st.form_submit_button("💾 Save & Recalculate Dashboard", type="primary")
                with bcol2:
                    del_cat = st.form_submit_button("🗑️ Delete Category")

                if save_cat:
                    db = SessionLocal()
                    db_cat = db.query(PF4CCategory).filter(PF4CCategory.id == cat["id"]).first()
                    if db_cat:
                        old_name = db_cat.name
                        db_cat.name = edit_name.strip()
                        db_cat.relevance_tier = edit_tier
                        db_cat.default_weight = float(edit_weight_pct) / 100.0
                        db_cat.keywords = edit_keywords.strip()
                        db_cat.is_active = edit_active
                        if old_name != db_cat.name:
                            db.query(BudgetLineItem).filter(BudgetLineItem.pf4c_pillar == old_name).update({"pf4c_pillar": db_cat.name})
                        db.commit()
                    db.close()
                    clear_pf4c_cache()
                    sync_weights_from_categories()
                    st.toast(f"Updated '{edit_name}' and recalculated dashboard weights!")
                    st.rerun()

                if del_cat:
                    db = SessionLocal()
                    db.query(PF4CCategory).filter(PF4CCategory.id == cat["id"]).delete()
                    db.commit()
                    db.close()
                    clear_pf4c_cache()
                    st.toast(f"Deleted category '{cat['name']}'.")
                    st.rerun()

    st.divider()
    st.subheader("➕ Add New PF4C Category")
    with st.form("add_new_category_form"):
        nc1, nc2, nc3 = st.columns([1.5, 1, 1])
        with nc1:
            new_cat_name = st.text_input("New Category Name", placeholder="e.g., Adolescent Development & Participation")
        with nc2:
            new_cat_tier = st.selectbox("Relevance Tier", ["Direct", "Indirect"])
        with nc3:
            new_cat_weight_pct = st.slider("Default Attribution Weight (%)", min_value=0, max_value=100, value=50, step=5)

        new_cat_keywords = st.text_area("Keywords (Thai & English)", placeholder="วัยรุ่น เยาวชน การมีส่วนร่วมของเด็ก ทักษะชีวิต adolescent skills participation")
        if st.form_submit_button("➕ Create Category", type="primary"):
            if new_cat_name.strip():
                db = SessionLocal()
                try:
                    db.add(PF4CCategory(
                        name=new_cat_name.strip(),
                        relevance_tier=new_cat_tier,
                        default_weight=float(new_cat_weight_pct) / 100.0,
                        keywords=new_cat_keywords.strip(),
                        is_active=True
                    ))
                    db.commit()
                    clear_pf4c_cache()
                    sync_weights_from_categories()
                    st.toast(f"Added category '{new_cat_name}'!")
                    st.rerun()
                except Exception as e:
                    db.rollback()
                    st.error(f"Could not create category: {e}")
                finally:
                    db.close()
            else:
                st.warning("Please enter a category name.")

with tab1:
    st.header("🔍 Search Budget Policies (English or Thai)")

    col1, col2, col3 = st.columns([2.5, 1, 1])
    with col1:
        search_query = st.text_input("Enter search query (e.g., 'human trafficking', 'เด็กปฐมวัย', 'ความยากจน')")
    with col2:
        min_score = st.slider("Minimum Relevance Score", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
    with col3:
        top_k = st.number_input("Max Results", min_value=1, max_value=50, value=10)
        include_ai_explain = st.checkbox("🤖 AI Match Explanation (Top 3)", value=False, help="Uses the configured Chat LLM (e.g. Gemma 4 31B) to explain why each top result matched your query.")

    if st.button("Search Database", type="primary"):
        if search_query:
            with st.spinner("Searching vectors..."):
                try:
                    results = search_budget_items(search_query, top_k=top_k, min_score=min_score)

                    if not results:
                        st.warning("No matching results found above the minimum score.")
                    else:
                        st.success(f"Found {len(results)} matches!")
                        for idx_r, res in enumerate(results):
                            with st.expander(f"Score: {res['dense_score']} | Page {res['page_number']}", expanded=(idx_r == 0)):
                                st.write(f"**Text:** {res['thai_text']}")
                                if include_ai_explain and idx_r < 3:
                                    with st.spinner("Generating AI explanation..."):
                                        st.info(f"🤖 **AI Match Explanation (`{os.getenv('CHAT_MODEL_NAME', 'Chat LLM')}`):** {explain_match(search_query, res['thai_text'])}")
                                if res.get("structured_data"):
                                    st.dataframe(pd.DataFrame(res["structured_data"]), width="stretch")
                except Exception as e:
                    st.error(f"Search Failed. Error: {e}")
        else:
            st.error("Please enter a query.")

with tab5:
    st.header("⚠️ Human-in-the-Loop (HITL) Review Queue")
    st.write("Review borderline child-relevance items or table rows requiring manual verification.")

    pending_items = get_pending_reviews()
    active_cat_names = [c["name"] for c in get_pf4c_categories_from_db()] + ["Non-Child"]

    if not pending_items:
        st.success("🎉 No pending items to review! All extracted data is clean.")
    else:
        st.write(f"**{len(pending_items)} items require review:**")

        for item in pending_items:
            with st.expander(f"⚠️ Review Item #{item['id']} | Document: {item['filename']} | Page: {item['page_number']}"):
                st.warning(f"**Reason for Flag:** {item['reason']}")
                st.text_area("Extracted Text Chunk", value=item['raw_text'], height=120, disabled=True, key=f"text_{item['id']}")
                st.write(f"**Auto-Extracted Numbers:** {item['extracted_numbers']}")

                with st.form(f"review_form_{item['id']}"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        new_budget = st.number_input("Budget Amount (Baht)", value=0.0, step=100000.0, key=f"budget_{item['id']}")
                        new_ministry_sel = st.selectbox("Ministry", options=THAI_SOCIAL_MINISTRIES, index=3, key=f"ministry_sel_{item['id']}")
                        if new_ministry_sel.startswith("Other"):
                            new_custom_min = st.text_input("Specify Ministry", value="", placeholder="e.g. สำนักนายกรัฐมนตรี", key=f"cmin_{item['id']}")
                            new_ministry = new_custom_min.strip() if new_custom_min.strip() else "Unknown"
                        else:
                            new_ministry = new_ministry_sel
                        new_year = st.number_input("Fiscal Year (BE)", value=2569, step=1, key=f"year_{item['id']}")
                    with col2:
                        new_plan = st.text_input("Strategic Plan", value="Manual Review", key=f"plan_{item['id']}")
                        new_project = st.text_input("Project / Program Name", value=item['raw_text'][:80], key=f"proj_{item['id']}")
                        new_tier = st.selectbox("Relevance Tier", ["Direct", "Indirect", "Unrelated"], key=f"tier_{item['id']}")
                    with col3:
                        new_pillar = st.selectbox("Primary PF4C Category", options=active_cat_names, key=f"pillar_{item['id']}")
                        new_sec_pillar = st.selectbox("Secondary Category (Optional)", options=["None"] + active_cat_names, key=f"sec_pillar_{item['id']}")
                        new_weight_pct = st.slider("Child Attribution Weight (%)", min_value=0, max_value=100, value=100 if new_tier == "Direct" else 30, step=5, key=f"wt_{item['id']}")

                    col_submit, col_delete = st.columns(2)
                    with col_submit:
                        approve = st.form_submit_button("✅ Approve & Save to Dashboard", type="primary")
                    with col_delete:
                        delete = st.form_submit_button("🗑️ Discard Non-Budget / Junk Data")

                    if approve:
                        db = SessionLocal()
                        new_item = BudgetLineItem(
                            document_id=item['document_id'],
                            page_number=item['page_number'],
                            fiscal_year=new_year,
                            ministry=new_ministry,
                            strategic_plan=new_plan,
                            project_name=new_project,
                            pf4c_pillar=new_pillar,
                            secondary_pillar=None if new_sec_pillar == "None" else new_sec_pillar,
                            relevance_tier=new_tier,
                            child_weight=float(new_weight_pct) / 100.0,
                            is_verified=True,
                            budget_amount=new_budget,
                            enriched_context=item['raw_text']
                        )
                        db.add(new_item)
                        db.query(PendingReview).filter(PendingReview.id == item['id']).delete()
                        db.commit()
                        db.close()
                        st.toast("Item approved and saved!")
                        st.rerun()

                    if delete:
                        db = SessionLocal()
                        db.query(PendingReview).filter(PendingReview.id == item['id']).delete()
                        db.commit()
                        db.close()
                        st.toast("Item discarded.")
                        st.rerun()

with tab_debug:
    st.header("🛠️ Developer & Pipeline Inspector")
    debug_mode = st.radio("Select Inspection View", ["📊 Extracted Tables (Grid & Post-Processed Pandas)", "📄 Semantic Text Chunks"], horizontal=True)

    if debug_mode.startswith("📊"):
        tables_list = get_raw_tables()
        if not tables_list:
            st.warning("No raw tables found.")
        else:
            for t in tables_list:
                with st.expander(f"📄 {t['Filename']} | Page {t['Page']}"):
                    try:
                        if t.get('table_html'):
                            st.subheader("Native HTML Table Layout")
                            st.markdown(t['table_html'], unsafe_allow_html=True)
                            st.divider()

                        st.subheader("Cleaned Pandas Representation (Post-Processing)")
                        df = pd.read_json(io.StringIO(t['table_json']), orient="records")
                        st.dataframe(df, width="stretch")
                    except Exception as e:
                        st.error(f"Could not render table: {e}")
    else:
        docs = get_document_list()
        if not docs:
            st.warning("No raw chunks available in the database.")
        else:
            doc_options = {"All Documents": None}
            for d in docs:
                doc_options[d["filename"]] = d["id"]

            selected_doc_name = st.selectbox("Filter by Document", options=list(doc_options.keys()))
            selected_doc_id = doc_options[selected_doc_name]

            raw_df = get_all_raw_chunks(doc_id=selected_doc_id)
            if raw_df.empty:
                st.warning("No chunks found for this document.")
            else:
                st.dataframe(raw_df, width="stretch")

with tab6:
    st.header("⚙️ AI Platform Models & System Settings")
    st.write("Active AI pipeline status. Settings are **locked in read-only mode** by default to prevent accidental changes.")

    current_embed_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    current_chat_model = os.getenv("CHAT_MODEL_NAME", "google/gemma-4-31b-it:free")
    current_engine = os.getenv("PARSER_BACKEND") or os.getenv("EXTRACTION_ENGINE") or "docling"
    current_docling_mode = os.getenv("DOCLING_MODE", "accurate")
    embed_endpoint = os.getenv("OPENAI_BASE_URL", "Local HuggingFace / Default")
    chat_endpoint = os.getenv("CHAT_BASE_URL", os.getenv("OPENAI_BASE_URL", "Default OpenAI"))

    has_embed_key = "✅ Key Set" if os.getenv("OPENAI_API_KEY") else "⚪ Local / No Key"
    has_chat_key = "✅ Key Set" if (os.getenv("CHAT_API_KEY") or os.getenv("OPENAI_API_KEY")) else "⚪ No Key"
    has_llama_key = "✅ Key Set" if os.getenv("LLAMA_CLOUD_API_KEY") else "⚪ No Key"

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        st.markdown(f"""
        <div class="ai-status-card">
            <div class="ai-status-label">1. Embedding & PF4C Tagging Model</div>
            <div class="ai-status-value">{current_embed_model}</div>
            <div class="ai-status-sub">Endpoint: {embed_endpoint} ({has_embed_key})</div>
        </div>
        """, unsafe_allow_html=True)
    with sc2:
        st.markdown(f"""
        <div class="ai-status-card accent-royal">
            <div class="ai-status-label">2. Chat & Reasoning LLM (Search Explainer)</div>
            <div class="ai-status-value">{current_chat_model}</div>
            <div class="ai-status-sub">Endpoint: {chat_endpoint} ({has_chat_key})</div>
        </div>
        """, unsafe_allow_html=True)
    with sc3:
        st.markdown(f"""
        <div class="ai-status-card accent-teal">
            <div class="ai-status-label">3. PDF Table Extraction Engine</div>
            <div class="ai-status-value">{current_engine}</div>
            <div class="ai-status-sub">LlamaCloud API: {has_llama_key}</div>
        </div>
        """, unsafe_allow_html=True)
    with sc4:
        st.markdown(f"""
        <div class="ai-status-card accent-orange">
            <div class="ai-status-label">4. Local Docling TableFormer Mode</div>
            <div class="ai-status-value">{current_docling_mode.upper()}</div>
            <div class="ai-status-sub">Grid structure recognition when using Docling</div>
        </div>
        """, unsafe_allow_html=True)

    if "unlock_ai_settings" not in st.session_state:
        st.session_state.unlock_ai_settings = False

    if not st.session_state.unlock_ai_settings:
        if st.button("🔓 Modify AI Settings", key="btn_unlock_ai"):
            st.session_state.unlock_ai_settings = True
            st.rerun()
    else:
        st.warning("⚠️ **Modification Mode Active** — Changes saved below will update `.env` and apply immediately.")
        if st.button("🔒 Lock Settings (Cancel)", key="btn_lock_ai"):
            st.session_state.unlock_ai_settings = False
            st.rerun()

        with st.form("env_form_settings"):
            embed_presets = [
                "nvidia/nemotron-3-embed-1b:free",
                "BAAI/bge-m3",
                "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
                "text-embedding-3-small",
                "text-embedding-3-large",
                "custom-api-model"
            ]
            e_idx = embed_presets.index(current_embed_model) if current_embed_model in embed_presets else 5

            chat_presets = [
                "google/gemma-4-31b-it:free",
                "meta-llama/llama-3.3-70b-instruct:free",
                "gpt-4o-mini",
                "gpt-4o",
                "custom-chat-model"
            ]
            c_idx = chat_presets.index(current_chat_model) if current_chat_model in chat_presets else 4

            col1, col2 = st.columns(2)
            with col1:
                selected_embed = st.selectbox("1. Embedding Model", embed_presets, index=e_idx)
                custom_embed = st.text_input("Custom Embedding Model ID (if custom)", value=os.getenv("CUSTOM_API_MODEL", current_embed_model if e_idx == 5 else ""))
                selected_chat = st.selectbox("2. Chat / Reasoning LLM", chat_presets, index=c_idx)
                custom_chat = st.text_input("Custom Chat Model ID (if custom)", value=current_chat_model if c_idx == 4 else "")
                parser_backend = st.selectbox("3. PDF Extraction Engine", ["llamaparse", "docling"], index=0 if current_engine.lower() == "llamaparse" else 1)
                docling_mode = st.selectbox("4. Docling TableFormer Mode", ["accurate", "fast"], index=0 if current_docling_mode.lower() == "accurate" else 1)

            with col2:
                base_url = st.text_input("Embedding Base URL", value=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"))
                api_key = st.text_input("Embedding API Key", type="password", value=os.getenv("OPENAI_API_KEY", ""))
                chat_base_url = st.text_input("Chat LLM Base URL", value=os.getenv("CHAT_BASE_URL", "https://openrouter.ai/api/v1"))
                chat_api_key = st.text_input("Chat LLM API Key", type="password", value=os.getenv("CHAT_API_KEY", ""))
                llama_key = st.text_input("LlamaCloud API Key (llx-...)", type="password", value=os.getenv("LLAMA_CLOUD_API_KEY", ""))

            if st.form_submit_button("💾 Save All to .env & Lock", type="primary"):
                import dotenv
                final_embed = custom_embed.strip() if (selected_embed == "custom-api-model" and custom_embed.strip()) else selected_embed
                final_chat = custom_chat.strip() if (selected_chat == "custom-chat-model" and custom_chat.strip()) else selected_chat

                dotenv_file = dotenv.find_dotenv() or ".env"
                if not os.path.exists(dotenv_file):
                    open(dotenv_file, "a").close()

                updates = {
                    "EMBEDDING_MODEL": final_embed,
                    "CUSTOM_API_MODEL": final_embed,
                    "CHAT_MODEL_NAME": final_chat,
                    "EXTRACTION_ENGINE": parser_backend,
                    "PARSER_BACKEND": parser_backend,
                    "DOCLING_MODE": docling_mode,
                    "OPENAI_BASE_URL": base_url,
                    "CHAT_BASE_URL": chat_base_url,
                }
                if api_key:
                    updates["OPENAI_API_KEY"] = api_key
                if chat_api_key:
                    updates["CHAT_API_KEY"] = chat_api_key
                if llama_key:
                    updates["LLAMA_CLOUD_API_KEY"] = llama_key

                for k, v in updates.items():
                    dotenv.set_key(dotenv_file, k, v)
                    os.environ[k] = v

                st.session_state.unlock_ai_settings = False
                st.toast("AI Models & Settings saved and locked!")
                st.rerun()

    st.divider()
    st.subheader("🧪 Demo & Mock-Up Data Visibility")
    st.write("Toggle whether synthetic multi-ministry & multi-year (`2567–2569`) mock-up rows (marked with `[MOCK]` and `🧪 Mock Demo`) are blended into the PF4C Dashboard.")
    new_mock_state = st.toggle(
        "🧪 Show Mock Multi-Ministry & Multi-Year (2567–2569) Demo Data on Dashboard",
        value=st.session_state.show_mock_data,
        key="toggle_mock_data_settings"
    )
    if new_mock_state != st.session_state.show_mock_data:
        import dotenv
        st.session_state.show_mock_data = new_mock_state
        dotenv_file = dotenv.find_dotenv() or ".env"
        if os.path.exists(dotenv_file):
            dotenv.set_key(dotenv_file, "SHOW_MOCK_DATA", "true" if new_mock_state else "false")
        os.environ["SHOW_MOCK_DATA"] = "true" if new_mock_state else "false"
        st.toast("Mock Demo Data is now ON" if new_mock_state else "Mock Demo Data is now HIDDEN (Showing real PDF data only)")
        st.rerun()

    st.divider()
    st.subheader("🗑️ Database Maintenance (Reset Uploaded Documents)")
    st.write("Clear all extracted rows from uploaded PDF/DOCX documents while keeping your **PF4C Categories & Weights**, **Ministry List**, and **AI Settings** intact.")
    if st.button("🗑️ Clear Uploaded PDF Database...", type="secondary"):
        confirm_clear_database_dialog()


