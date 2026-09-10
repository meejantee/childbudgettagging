import streamlit as st
import pandas as pd
import plotly.express as px
import os
import json
import io
from models import SessionLocal, BudgetLineItem, PendingReview, BudgetItem, RawDocument
from search import search_budget_items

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

def get_all_raw_chunks():
    db = SessionLocal()
    data = db.query(BudgetItem).limit(100).all() # Limit to 100 for browser performance
    db.close()

    if not data:
        return pd.DataFrame()

    return pd.DataFrame([{
        "ID": item.id,
        "Page": item.page_number,
        "Semantic Text Chunk": item.thai_text,
        "Extracted Numbers": item.numerical_data
    } for item in data])

def get_raw_tables():
    db = SessionLocal()
    data = db.query(RawDocument).all()
    db.close()

    tables_list = []
    for doc in data:
        if doc.raw_tables:
            for t in doc.raw_tables:
                tables_list.append({
                    "Doc ID": doc.id,
                    "Filename": doc.filename,
                    "Page": t.get("page", "Unknown"),
                    "table_json": t.get("table_json", "[]")
                })
    return tables_list


st.title("📊 UNICEF Thailand: Budget Analysis System")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔍 Semantic Search",
    "📈 Data Dashboard",
    "📄 Raw Text Chunks",
    "📊 Raw Tables",
    "⚠️ HITL Queue",
    "⚙️ AI Settings"
])

with tab1:
    st.header("Search Budget Policies (English or Thai)")

    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input("Enter search query (e.g., 'human trafficking', 'เด็กปฐมวัย')")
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
                                st.write(f"**Bounding Box:** {res['bounding_box']}")
                except Exception as e:
                    st.error(f"Search Failed. Are you using OpenAI without a valid API key? Error: {e}")
        else:
            st.error("Please enter a query.")

with tab2:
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

with tab3:
    st.header("Raw Semantic Text Chunks")
    st.write("This shows the flattened semantic text chunks exactly as they are fed to the Vector Embedding model.")
    raw_df = get_all_raw_chunks()
    if raw_df.empty:
        st.warning("No raw chunks available in the database.")
    else:
        st.dataframe(raw_df, use_container_width=True)

with tab4:
    st.header("Step 1 Debugging: Raw Extracted Tables")
    st.write("This tab shows the exact grid layouts Docling detected *before* it flattened them into text chunks. Use this to verify if PDF columns are bleeding together.")

    tables_list = get_raw_tables()
    if not tables_list:
        st.warning("No raw tables found. Make sure you have extracted a PDF with the latest pipeline code.")
    else:
        for t in tables_list:
            with st.expander(f"📄 {t['Filename']} | Page {t['Page']}"):
                try:
                    # Wrap json string in io.StringIO to prevent Pandas deprecation warnings
                    df = pd.read_json(io.StringIO(t['table_json']), orient="records")
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not render table: {e}")

with tab5:
    st.header("Human-in-the-Loop (HITL) Queue")
    st.write("These items failed automated numeric validation and require manual review before entering the structured database.")

    pending_df = get_pending_reviews()

    if pending_df.empty:
        st.success("🎉 No pending items to review! All extracted data is clean.")
    else:
        st.dataframe(pending_df, use_container_width=True)

with tab6:
    st.header("AI Model Configuration")
    st.write("Switch between local open-source models and Cloud APIs dynamically.")

    current_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    st.info(f"**Currently Active Model in backend:** {current_model}")
    st.write("*Note: To fully apply a new model to your data, you must update your `.env` file, wipe the database (`docker-compose down -v`), and re-run `pipeline.py` so the new vectors are generated.*")

    st.subheader("Update Environment Settings")
    st.write("Use this form to dynamically update your local `.env` file for the next time you run the backend.")

    with st.form("env_form"):
        selected_model = st.selectbox(
            "Select Embedding Model Architecture",
            [
                "BAAI/bge-m3",
                "Alibaba-NLP/gte-Qwen2-1.5B-instruct",
                "text-embedding-3-small"
            ],
            index=0 if "bge" in current_model.lower() else (2 if "text-embedding" in current_model.lower() else 1)
        )

        api_key = st.text_input("OpenAI API Key (sk-...)", type="password", value=os.getenv("OPENAI_API_KEY", ""))

        if st.form_submit_button("Save to .env"):
            import dotenv
            # Clean up the display name to just the actual model identifier
            clean_model_name = selected_model.split(" ")[0]

            # Safely write to physical .env file without destroying other variables
            dotenv_file = dotenv.find_dotenv()
            if not dotenv_file:
                # Fallback if no .env exists yet
                dotenv_file = ".env"
                open(dotenv_file, 'a').close()

            dotenv.set_key(dotenv_file, "EMBEDDING_MODEL", clean_model_name)
            if api_key:
                dotenv.set_key(dotenv_file, "OPENAI_API_KEY", api_key)

            # Dynamically update the LIVE Python memory so the Search tab updates instantly
            os.environ["EMBEDDING_MODEL"] = clean_model_name
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key

            st.toast("Settings Saved! Restarting UI...")
            st.rerun() # Forces Streamlit to instantly reload the app with the new environment variables
