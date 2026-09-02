import streamlit as st
import pandas as pd
import plotly.express as px
from models import SessionLocal, BudgetLineItem, PendingReview

st.set_page_config(page_title="Semantic Policy & Budget Analysis", layout="wide")

def get_budget_data():
    db = SessionLocal()
    data = db.query(BudgetLineItem).all()
    db.close()

    if not data:
        return pd.DataFrame()

    return pd.DataFrame([{
        "Fiscal Year": item.fiscal_year,
        "Ministry": item.ministry,
        "Strategic Plan": item.strategic_plan,
        "Budget Amount": item.budget_amount
    } for item in data])

def get_pending_reviews():
    db = SessionLocal()
    data = db.query(PendingReview).all()
    db.close()

    if not data:
        return pd.DataFrame()

    return pd.DataFrame([{
        "ID": item.id,
        "Page": item.page_number,
        "Text": item.raw_text,
        "Reason": item.reason
    } for item in data])

st.title("📊 UNICEF Thailand: Budget Analysis System")

tab1, tab2 = st.tabs(["📈 Visualization Dashboard", "⚠️ HITL Pending Review"])

with tab1:
    st.header("Budget Trends")
    df = get_budget_data()

    if df.empty:
        st.warning("No structured budget data available. Please run the extraction pipeline.")
    else:
        # Standardize Fiscal Years (simple mapping example)
        # Often Thai plans might say FY2567 or 2024. Let's normalize it visually if needed.

        # Interactive filters
        selected_ministries = st.multiselect("Filter by Ministry", options=df["Ministry"].unique(), default=df["Ministry"].unique())
        filtered_df = df[df["Ministry"].isin(selected_ministries)]

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Budget Allocation by Ministry")
            fig1 = px.pie(filtered_df, values='Budget Amount', names='Ministry', hole=0.3)
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("Year-over-Year Budget Trends")
            trend_data = filtered_df.groupby(['Fiscal Year', 'Ministry'])['Budget Amount'].sum().reset_index()
            fig2 = px.line(trend_data, x='Fiscal Year', y='Budget Amount', color='Ministry', markers=True)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Structured Database View")
        st.dataframe(filtered_df)

with tab2:
    st.header("Human-in-the-Loop (HITL) Queue")
    st.write("These items failed automated numeric validation and require manual review before entering the structured database.")

    pending_df = get_pending_reviews()

    if pending_df.empty:
        st.success("🎉 No pending items to review! All extracted data is clean.")
    else:
        st.dataframe(pending_df, use_container_width=True)
        # In a fully fleshed out app, you would add an edit form here to correct and approve items.
