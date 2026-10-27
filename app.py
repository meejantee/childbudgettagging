import streamlit as st
import pandas as pd
import datetime
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import io
import time
import tempfile
from models import SessionLocal, BudgetLineItem, PendingReview, BudgetItem, RawDocument, PF4CCategory
from search import search_budget_items
from pipeline import process_file, sync_weights_from_categories, clear_pf4c_cache
from db_setup import init_db

st.set_page_config(page_title="UNICEF Thailand: Child Budget Tagging (PF4C)", layout="wide")

# UNICEF Brand Color Palette & Clean Light UI Styling
UNICEF_COLORS = {
    "Direct": "#1CABE2",       # UNICEF Cyan Blue
    "Indirect": "#F26A21",     # UNICEF Warm Orange
    "Unrelated": "#CBD5E1",    # Soft Slate Grey
}

CATEGORY_PALETTE = [
    "#1CABE2",  # UNICEF Cyan
    "#00833D",  # UNICEF Green
    "#F26A21",  # UNICEF Orange
    "#6A1E74",  # UNICEF Purple
    "#FFC20E",  # UNICEF Amber Yellow
    "#0058AB",  # Deep Azure
    "#E2231A",  # Coral Red
    "#94A3B8"   # Muted Slate
]

st.markdown("""
<style>
    /* Main background & typography */
    .stApp {
        background-color: #F7FAFC;
        color: #0F2942;
    }
    /* Banner Header */
    .unicef-banner {
        background: linear-gradient(135deg, #0058AB 0%, #1CABE2 100%);
        color: white;
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 12px rgba(28, 171, 226, 0.18);
    }
    .unicef-banner h1 {
        color: white !important;
        font-size: 1.75rem !important;
        margin: 0 0 0.25rem 0 !important;
        font-weight: 700 !important;
    }
    .unicef-banner p {
        color: #E6F6FC !important;
        margin: 0 !important;
        font-size: 0.96rem !important;
    }
    /* KPI Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #1CABE2;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 2px 6px rgba(15, 41, 66, 0.05);
    }
    div[data-testid="stMetricLabel"] > div {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] > div {
        color: #0F2942 !important;
        font-weight: 700 !important;
    }
    /* Tabs styling */
    button[data-baseweb="tab"] {
        font-weight: 600 !important;
        color: #334155 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #0058AB !important;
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
            "Strategic Plan": strat,
            "Project / Plan Name": proj,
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
            "Source": "Mock Demo"
        })
    return pd.DataFrame(rows)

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
            if pillar in cat_weights and not item.is_verified:
                tier = cat_weights[pillar][0]
                weight = cat_weights[pillar][1]
            elif weight is None:
                weight = 0.0
            weight = float(weight)
            gross_baht = float(item.budget_amount or 0.0)
            weighted_baht = gross_baht * weight

            ministry_label = item.ministry if item.ministry and item.ministry != "Unknown" else "กระทรวงมหาดไทย (MoI)"

            rows.append({
                "ID": item.id,
                "Doc ID": item.document_id,
                "Page": item.page_number,
                "Fiscal Year": item.fiscal_year,
                "Ministry": ministry_label,
                "Strategic Plan": item.strategic_plan or "Unknown",
                "Project / Plan Name": item.project_name or "Unknown",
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
                "Source": "Extracted PDF"
            })
        return pd.DataFrame(rows)
    finally:
        db.close()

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


st.markdown("""
<div class="unicef-banner">
    <h1>📊 UNICEF Thailand: Child Budget Tagging & PF4C Intelligence</h1>
    <p>Public Finance for Children (PF4C) • Direct & Indirect Child Investment Tracking across Ministries & Fiscal Years</p>
</div>
""", unsafe_allow_html=True)

tab0, tab2, tab_weights, tab1, tab5, tab_debug, tab6 = st.tabs([
    "📂 Upload & Process",
    "📈 PF4C Child Budget Dashboard",
    "⚖️ Category & Weight Manager",
    "🔍 Semantic Search",
    "⚠️ HITL Review Queue",
    "🛠️ Debug Inspector",
    "⚙️ AI Settings"
])

with tab0:
    st.header("Ingest New Budget Document")
    st.write("Upload a PDF or Word document to parse, filter out non-budget/KPI pages, and classify child-related investments.")

    if "processing" not in st.session_state:
        st.session_state.processing = False

    if not st.session_state.processing:
        if "upload_meta" not in st.session_state:
            current_christian_year = datetime.datetime.now().year
            current_thai_year = current_christian_year + 543

            if "year_be" not in st.session_state:
                st.session_state.year_be = current_thai_year
            if "year_ce" not in st.session_state:
                st.session_state.year_ce = current_christian_year

            def update_from_be():
                if st.session_state.year_be > 0:
                    st.session_state.year_ce = st.session_state.year_be - 543
                else:
                    st.session_state.year_ce = 0

            def update_from_ce():
                if st.session_state.year_ce > 0:
                    st.session_state.year_be = st.session_state.year_ce + 543
                else:
                    st.session_state.year_be = 0

            uploaded_file = st.file_uploader("Choose a PDF or DOCX file", type=["pdf", "docx"])

            col1, col2, col3 = st.columns(3)
            with col1:
                sub1, sub2 = st.columns(2)
                with sub1:
                    st.number_input("Budget Year (BE)", min_value=0, max_value=3500, key="year_be", on_change=update_from_be, help="Leave 0 to Auto-Detect from PDF")
                with sub2:
                    st.number_input("Budget Year (CE)", min_value=0, max_value=2950, key="year_ce", on_change=update_from_ce, help="Leave 0 to Auto-Detect from PDF")
            with col2:
                ministry = st.text_input("Ministry / Department", value="", placeholder="e.g. กระทรวงมหาดไทย (MoI)")
            with col3:
                doc_type = st.text_input("Document Type", value="Annual Budget Plan")

            chunk_size = st.number_input("Pages per chunk (Save RAM & Checkpoint Progress)", min_value=1, max_value=200, value=25)

            submitted = st.button("Review & Start Processing", type="primary")

            if submitted:
                if uploaded_file is not None:
                    by = st.session_state.year_be
                    st.session_state.upload_meta = {
                        "budget_year": None if by == 0 else int(by),
                        "ministry": ministry,
                        "doc_type": doc_type,
                        "chunk_size": chunk_size
                    }
                    st.session_state.uploaded_file = uploaded_file
                    st.rerun()
                else:
                    st.warning("Please upload a file first.")
        else:
            st.warning("⚠️ **Review your configuration before starting**")
            st.write(f"**File:** {st.session_state.uploaded_file.name}")
            st.write(f"**Year:** {st.session_state.upload_meta['budget_year']}")
            st.write(f"**Ministry:** {st.session_state.upload_meta['ministry']}")
            st.write(f"**Type:** {st.session_state.upload_meta['doc_type']}")
            st.write(f"**Pages per chunk:** {st.session_state.upload_meta['chunk_size']}")

            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("✅ Confirm & Start Pipeline", type="primary"):
                    st.session_state.processing = True
                    st.rerun()
            with col_b:
                if st.button("❌ Cancel"):
                    del st.session_state.upload_meta
                    del st.session_state.uploaded_file
                    st.rerun()

    if st.session_state.processing:
        st.info("Pipeline is locked and running. Upload form hidden to prevent duplicates.")

        stop_button_placeholder = st.empty()
        timer_placeholder = st.empty()

        if stop_button_placeholder.button("🛑 Stop Processing Early (Safe Halt)"):
            st.session_state.stop_requested = True
            st.toast("Stop requested! Will halt after current chunk completes...")

        import threading

        class PipelineThread(threading.Thread):
            def __init__(self, file_path, budget_year, department, doc_type, chunk_size):
                super().__init__()
                self.file_path = file_path
                self.budget_year = budget_year
                self.department = department
                self.doc_type = doc_type
                self.chunk_size = chunk_size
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
                        stop_event=self.stop_event
                    )
                    self.success = True
                except Exception as e:
                    self.exception = e

        if "pipeline_thread" not in st.session_state:
            safe_filename = os.path.basename(st.session_state.uploaded_file.name).replace(" ", "_")
            tmp_path = os.path.join(tempfile.gettempdir(), safe_filename)

            with open(tmp_path, "wb") as f:
                f.write(st.session_state.uploaded_file.getvalue())

            by_meta = st.session_state.upload_meta['budget_year']
            st.session_state.pipeline_thread = PipelineThread(
                file_path=tmp_path,
                budget_year=int(by_meta) if by_meta else None,
                department=st.session_state.upload_meta['ministry'],
                doc_type=st.session_state.upload_meta['doc_type'],
                chunk_size=int(st.session_state.upload_meta['chunk_size'])
            )
            st.session_state.start_time = time.time()
            st.session_state.stop_requested = False
            st.session_state.tmp_path = tmp_path

            st.session_state.pipeline_thread.start()

        pipeline_thread = st.session_state.pipeline_thread

        if pipeline_thread.is_alive():
            if st.session_state.get("stop_requested"):
                pipeline_thread.stop_event.set()
                timer_placeholder.warning("⏳ Halting... Please wait for the current chunk to finish saving to database.")
            else:
                elapsed = int(time.time() - st.session_state.start_time)
                mins, secs = divmod(elapsed, 60)
                hours, mins = divmod(mins, 60)
                time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"
                timer_placeholder.info(f"⏳ **Processing Time:** {time_str}\n\n*Fast pre-check is automatically skipping non-budget, TOC, KPI, and multi-year commitment pages.*")

            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=1000, key="timer_refresh")
        else:
            timer_placeholder.empty()
            stop_button_placeholder.empty()

            if pipeline_thread.success:
                if st.session_state.get("stop_requested"):
                    st.warning("⚠️ Processing stopped early. You can upload the same file again later to resume progress.")
                else:
                    end_time = time.time()
                    elapsed = int(end_time - st.session_state.start_time)
                    mins, secs = divmod(elapsed, 60)
                    hours, mins = divmod(mins, 60)
                    time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"

                    st.success(f"✅ Pipeline completed successfully in {time_str}!")
                    st.info("You can now browse the PF4C Child Budget Dashboard.")
            else:
                st.error(f"Pipeline failed: {str(pipeline_thread.exception)}")

            if os.path.exists(st.session_state.tmp_path):
                try:
                    os.remove(st.session_state.tmp_path)
                except Exception as cleanup_err:
                    print(f"Warning: could not remove tmp file: {cleanup_err}")

        if st.button("Process Another Document"):
            for key in ["processing", "upload_meta", "uploaded_file", "pipeline_thread", "start_time", "stop_requested", "tmp_path"]:
                st.session_state.pop(key, None)
            st.rerun()

with tab2:
    df_real = get_budget_data()
    cat_weights = {c["name"]: (c["relevance_tier"], c["default_weight"]) for c in get_pf4c_categories_from_db()}

    top_bar1, top_bar2 = st.columns([2.5, 1.5])
    with top_bar1:
        st.subheader("📈 Public Finance for Children (PF4C) Executive Dashboard")
    with top_bar2:
        use_mock_demo = st.checkbox(
            "🧪 Include Mock Multi-Ministry & Multi-Year (2567–2569) Demo Data",
            value=True,
            help="Blends mock data for MoE, MoPH, MSDHS, and MoI across FY 2567–2569 with your extracted PDF data so you can test All-Ministry, Single-Ministry, and Year-over-Year views immediately."
        )

    df_mock = get_mock_pf4c_demo_dataframe(cat_weights) if use_mock_demo else pd.DataFrame()
    if not df_real.empty and not df_mock.empty:
        df_all = pd.concat([df_real, df_mock], ignore_index=True)
    elif not df_real.empty:
        df_all = df_real
    else:
        df_all = df_mock

    if df_all.empty:
        st.warning("No budget data available. Upload a budget PDF or enable the Mock Demo Data checkbox above.")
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
                        text_auto=",.1f",
                        color_discrete_map={
                            "Budget (Million Baht)": "#93C5FD",
                            "Weighted Child Budget (Million Baht)": "#0058AB"
                        }
                    )
                    fig_bar.update_layout(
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
                    text_auto=",.1f",
                    color_discrete_map=UNICEF_COLORS
                )
                fig_min.update_layout(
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

                mk1, mk2, mk3, mk4 = st.columns(4)
                mk1.metric(f"{focus_ministry} Total", f"฿{m_tot:,.2f}M", f"{len(min_df)} budget line items")
                mk2.metric("Weighted Child Investment", f"฿{m_weighted_tot:,.2f}M", f"{m_share:.1f}% of Ministry budget")
                mk3.metric("Direct Child Programmes", f"฿{m_direct:,.2f}M", "100% attributed to children")
                mk4.metric("Partial / Indirect (Weighted)", f"฿{m_indirect_w:,.2f}M", "Family & community support")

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
                    fig_donut.update_layout(margin=dict(t=15, l=10, r=10, b=10), height=380, paper_bgcolor="#FFFFFF")
                    st.plotly_chart(fig_donut, width="stretch")

                with mc2:
                    st.markdown("#### Breakdown by Strategic Plan (`ยุทธศาสตร์`)")
                    strat_df = (
                        min_df.groupby(["Strategic Plan", "Relevance Tier"], as_index=False)["Budget (Million Baht)"]
                        .sum()
                        .sort_values("Budget (Million Baht)", ascending=True)
                    )
                    fig_strat = px.bar(
                        strat_df,
                        x="Budget (Million Baht)",
                        y="Strategic Plan",
                        color="Relevance Tier",
                        orientation="h",
                        color_discrete_map=UNICEF_COLORS,
                        text_auto=",.1f"
                    )
                    fig_strat.update_layout(margin=dict(t=15, l=10, r=10, b=10), height=380, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
                    st.plotly_chart(fig_strat, width="stretch")

                st.markdown(f"#### Top Programmes & Projects in {focus_ministry}")
                st.dataframe(
                    min_df[[
                        "Page", "Fiscal Year", "Strategic Plan", "Project / Plan Name",
                        "PF4C Category", "Secondary Category", "Relevance Tier", "Child Weight (%)",
                        "Budget (Million Baht)", "Weighted Child Budget (Million Baht)"
                    ]].sort_values("Weighted Child Budget (Million Baht)", ascending=False),
                    width="stretch"
                )

        # --- SUB-TAB 3: YEAR-OVER-YEAR (YoY) COMPARISON ---
        with sub_yoy:
            all_avail_years = sorted(non_summary_df["Fiscal Year"].dropna().unique().tolist())
            if len(all_avail_years) < 2:
                st.info("Only 1 Fiscal Year is currently in the dataset. Enable the '🧪 Include Mock Multi-Ministry & Multi-Year (2567–2569) Demo Data' toggle at the top right, or upload another year's PDF to compare Year-over-Year trends!")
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
                        text_auto=",.1f",
                        color_discrete_sequence=["#94A3B8", "#1CABE2"]
                    )
                    fig_yoy_bar.update_layout(margin=dict(t=15, l=10, r=10, b=10), height=390, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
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
                    fig_trend.update_layout(margin=dict(t=15, l=10, r=10, b=10), height=390, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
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
            st.dataframe(table_df[display_cols], width="stretch")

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

    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input("Enter search query (e.g., 'human trafficking', 'เด็กปฐมวัย', 'ความยากจน')")
    with col2:
        min_score = st.slider("Minimum Relevance Score", min_value=0.0, max_value=1.0, value=0.4, step=0.05)
        top_k = st.number_input("Max Results", min_value=1, max_value=50, value=10)

    if st.button("Search Database", type="primary"):
        if search_query:
            with st.spinner("Searching vectors..."):
                try:
                    results = search_budget_items(search_query, top_k=top_k, min_score=min_score)

                    if not results:
                        st.warning("No matching results found above the minimum score.")
                    else:
                        st.success(f"Found {len(results)} matches!")
                        for res in results:
                            with st.expander(f"Score: {res['dense_score']} | Page {res['page_number']}"):
                                st.write(f"**Text:** {res['thai_text']}")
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
                        new_ministry = st.text_input("Ministry", value="กระทรวงมหาดไทย (MoI)", key=f"ministry_{item['id']}")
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
    st.header("⚙️ AI Model Configuration")
    st.write("Switch between local open-source models and Cloud APIs dynamically.")

    current_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    current_engine = os.getenv("PARSER_BACKEND") or os.getenv("EXTRACTION_ENGINE") or "docling"

    st.info(f"**Currently Active Embedding Model:** `{current_model}` | **PDF Extraction Engine:** `{current_engine}`")

    with st.form("env_form"):
        idx = 0
        if "gte-qwen2" in current_model.lower():
            idx = 1
        elif "small" in current_model.lower():
            idx = 2
        elif "large" in current_model.lower():
            idx = 3
        elif current_model not in ("BAAI/bge-m3",):
            idx = 4

        col1, col2 = st.columns(2)
        with col1:
            selected_model = st.selectbox(
                "Select Embedding Model Architecture",
                [
                    "BAAI/bge-m3",
                    "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
                    "text-embedding-3-small",
                    "text-embedding-3-large (Recommended API)",
                    "custom-api-model"
                ],
                index=idx
            )
            custom_model = st.text_input("Custom Model Name (if using custom-api-model)", value=os.getenv("CUSTOM_API_MODEL", current_model if idx == 4 else ""))
            parser_backend = st.selectbox("PDF Extraction Engine", ["docling", "llamaparse"], index=1 if current_engine.lower() == "llamaparse" else 0)

        with col2:
            api_key = st.text_input("Embedding API Key (sk-...)", type="password", value=os.getenv("OPENAI_API_KEY", ""))
            base_url = st.text_input("Embedding API Base URL (e.g. https://openrouter.ai/api/v1)", value=os.getenv("OPENAI_BASE_URL", ""))
            llama_key = st.text_input("LlamaCloud API Key (llx-...)", type="password", value=os.getenv("LLAMA_CLOUD_API_KEY", ""))

        if st.form_submit_button("Save to .env"):
            import dotenv
            clean_model_name = selected_model.split(" ")[0]
            if clean_model_name == "custom-api-model" and custom_model:
                clean_model_name = custom_model

            dotenv_file = dotenv.find_dotenv()
            if not dotenv_file:
                dotenv_file = ".env"
                open(dotenv_file, 'a').close()

            dotenv.set_key(dotenv_file, "EMBEDDING_MODEL", clean_model_name)
            dotenv.set_key(dotenv_file, "PARSER_BACKEND", parser_backend)
            dotenv.set_key(dotenv_file, "EXTRACTION_ENGINE", parser_backend)

            if api_key:
                dotenv.set_key(dotenv_file, "OPENAI_API_KEY", api_key)
            if base_url:
                dotenv.set_key(dotenv_file, "OPENAI_BASE_URL", base_url)
            if llama_key:
                dotenv.set_key(dotenv_file, "LLAMA_CLOUD_API_KEY", llama_key)

            os.environ["EMBEDDING_MODEL"] = clean_model_name
            os.environ["PARSER_BACKEND"] = parser_backend
            os.environ["EXTRACTION_ENGINE"] = parser_backend
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            if base_url:
                os.environ["OPENAI_BASE_URL"] = base_url
            if llama_key:
                os.environ["LLAMA_CLOUD_API_KEY"] = llama_key

            st.toast("Settings Saved! Restarting UI...")
            st.rerun()
