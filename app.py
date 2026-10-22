import streamlit as st
import pandas as pd
import datetime
import plotly.express as px
import os
import json
import io
import time
import tempfile
from models import SessionLocal, BudgetLineItem, PendingReview, BudgetItem, RawDocument
from search import search_budget_items
from pipeline import process_file
from db_setup import init_db

st.set_page_config(page_title="Semantic Policy & Budget Analysis", layout="wide")

@st.cache_resource
def setup_database():
    try:
        init_db()
    except Exception as e:
        st.error(f"Failed to initialize database: {e}")

setup_database()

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
    from sqlalchemy.orm import joinedload
    db = SessionLocal()
    data = db.query(PendingReview).options(joinedload(PendingReview.document)).all()

    if not data:
        db.close()
        return []

    # We return the actual objects or dictionaries we can iterate over in Streamlit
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
    db.close()
    return results

def get_all_raw_chunks(doc_id=None):
    from sqlalchemy.orm import joinedload
    db = SessionLocal()
    query = db.query(BudgetItem).options(joinedload(BudgetItem.document))
    if doc_id:
        query = query.filter(BudgetItem.document_id == doc_id)

    data = query.limit(500).all() # Bump limit slightly since it's filterable now

    if not data:
        db.close()
        return pd.DataFrame()

    result = pd.DataFrame([{
        "ID": item.id,
        "Filename": item.document.filename if item.document else "Unknown",
        "Page": item.page_number,
        "Semantic Text Chunk": item.thai_text,
        "Extracted Numbers": item.numerical_data
    } for item in data])

    db.close()
    return result

def get_document_list():
    db = SessionLocal()
    docs = db.query(RawDocument.id, RawDocument.filename).all()
    db.close()
    return [{"id": d.id, "filename": d.filename} for d in docs]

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
                    "table_json": t.get("table_json", "[]"),
                    "table_html": t.get("table_html", None)
                })
    return tables_list


st.title("📊 UNICEF Thailand: Budget Analysis System")

tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📂 Upload & Process",
    "🔍 Semantic Search",
    "📈 Data Dashboard",
    "📄 Raw Text Chunks",
    "📊 Raw Tables",
    "⚠️ HITL Queue",
    "⚙️ AI Settings"
])

with tab0:
    st.header("Ingest New Budget Document")
    st.write("Upload a PDF or Word document to parse, clean, and embed into the vector database.")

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
                ministry = st.text_input("Ministry / Department", value="", placeholder="Ministry or Department")
            with col3:
                doc_type = st.text_input("Document Type", value="Annual Budget Plan")

            chunk_size = st.number_input("Pages per chunk (Save RAM)", min_value=1, max_value=200, value=50)

            submitted = st.button("Review & Start Processing")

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
            # Show confirmation dialog if data exists
            st.warning("⚠️ **Review your configuration before starting**")
            st.write(f"**File:** {st.session_state.uploaded_file.name}")
            st.write(f"**Year:** {st.session_state.upload_meta['budget_year']}")
            st.write(f"**Ministry:** {st.session_state.upload_meta['ministry']}")
            st.write(f"**Type:** {st.session_state.upload_meta['doc_type']}")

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

        # Only start the thread if it hasn't been started yet
        if "pipeline_thread" not in st.session_state:
            # We use a predictable temp file path in tempfile.gettempdir()
            safe_filename = os.path.basename(st.session_state.uploaded_file.name).replace(" ", "_")
            tmp_path = os.path.join(tempfile.gettempdir(), safe_filename)

            with open(tmp_path, "wb") as f:
                f.write(st.session_state.uploaded_file.getvalue())

            st.session_state.pipeline_thread = PipelineThread(
                file_path=tmp_path,
                budget_year=int(st.session_state.upload_meta['budget_year']),
                department=st.session_state.upload_meta['ministry'],
                doc_type=st.session_state.upload_meta['doc_type'],
                chunk_size=int(st.session_state.upload_meta['chunk_size'])
            )
            st.session_state.start_time = time.time()
            st.session_state.stop_requested = False
            st.session_state.tmp_path = tmp_path

            st.session_state.pipeline_thread.start()

        pipeline_thread = st.session_state.pipeline_thread

        # UI Loop
        if pipeline_thread.is_alive():
            if st.session_state.get("stop_requested"):
                pipeline_thread.stop_event.set()
                timer_placeholder.warning("⏳ Halting... Please wait for the current chunk to finish saving to database.")
            else:
                elapsed = int(time.time() - st.session_state.start_time)
                mins, secs = divmod(elapsed, 60)
                hours, mins = divmod(mins, 60)
                time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"
                timer_placeholder.info(f"⏳ **Processing Time:** {time_str}\n\n*Please do not close this tab. Processing an 850-page PDF can take 2-4 hours on a laptop CPU.*")

            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=1000, key="timer_refresh")
        else:
            # Clean up UI post-processing (only execute after thread has finished)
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
                    st.info("You can now browse the results in the other tabs.")
            else:
                st.error(f"Pipeline failed: {str(pipeline_thread.exception)}")

            if os.path.exists(st.session_state.tmp_path):
                try:
                    os.remove(st.session_state.tmp_path)
                except Exception as cleanup_err:
                    print(f"Warning: could not remove tmp file: {cleanup_err}")

        # Reset State
        if st.button("Process Another Document"):
            for key in ["processing", "upload_meta", "uploaded_file", "pipeline_thread", "start_time", "stop_requested", "tmp_path"]:
                st.session_state.pop(key, None)
            st.rerun()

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
                    if t.get('table_html'):
                        st.subheader("Native HTML Table Layout (Shows Merged Cells)")
                        # Use Streamlit's markdown to render raw HTML safely
                        st.markdown(t['table_html'], unsafe_allow_html=True)
                        st.divider()

                    st.subheader("Cleaned Pandas Representation (Post-Processing)")
                    # Wrap json string in io.StringIO to prevent Pandas deprecation warnings
                    df = pd.read_json(io.StringIO(t['table_json']), orient="records")
                    st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Could not render table: {e}")

with tab5:
    st.header("Human-in-the-Loop (HITL) Queue")
    st.write("These items failed automated numeric validation and require manual review before entering the structured database.")

    pending_items = get_pending_reviews()

    if not pending_items:
        st.success("🎉 No pending items to review! All extracted data is clean.")
    else:
        st.write(f"**{len(pending_items)} items require review:**")

        for item in pending_items:
            with st.expander(f"⚠️ Review Item #{item['id']} | Document: {item['filename']} | Page: {item['page_number']}"):
                st.error(f"**Reason for Flag:** {item['reason']}")
                st.text_area("Extracted Text Chunk", value=item['raw_text'], height=150, disabled=True, key=f"text_{item['id']}")
                st.write(f"**Auto-Extracted Numbers:** {item['extracted_numbers']}")

                with st.form(f"review_form_{item['id']}"):
                    st.write("Provide manual corrections to save to the structured dashboard:")
                    col1, col2 = st.columns(2)
                    with col1:
                        # Forms with multiple instances must have unique keys for all inputs in Streamlit
                        new_budget = st.number_input("Correct Budget Amount (Baht)", value=0.0, step=1000.0, key=f"budget_{item['id']}")
                        new_ministry = st.text_input("Ministry", value="Unknown", key=f"ministry_{item['id']}")
                    with col2:
                        new_year = st.number_input("Fiscal Year", value=2567, step=1, key=f"year_{item['id']}")
                        new_plan = st.text_input("Strategic Plan", value="Manual Entry", key=f"plan_{item['id']}")

                    col_submit, col_delete = st.columns(2)
                    with col_submit:
                        approve = st.form_submit_button("✅ Approve & Save", type="primary")
                    with col_delete:
                        delete = st.form_submit_button("🗑️ Discard Junk Data")

                    if approve:
                        db = SessionLocal()
                        # Add to structured DB
                        new_item = BudgetLineItem(
                            document_id=item['document_id'],
                            fiscal_year=new_year,
                            ministry=new_ministry,
                            strategic_plan=new_plan,
                            budget_amount=new_budget
                        )
                        db.add(new_item)
                        # Remove from pending queue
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
                        st.toast("Junk data discarded.")
                        st.rerun()

with tab6:
    st.header("AI Model Configuration")
    st.write("Switch between local open-source models and Cloud APIs dynamically.")

    current_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    st.info(f"**Currently Active Model in backend:** {current_model}")
    st.write("*Note: To fully apply a new model to your data, you must update your `.env` file, wipe the database (`docker-compose down -v`), and re-run `pipeline.py` so the new vectors are generated.*")

    st.subheader("Update Environment Settings")
    st.write("Use this form to dynamically update your local `.env` file for the next time you run the backend.")

    with st.form("env_form"):
        # Determine current index
        idx = 0
        if "gte-qwen2" in current_model.lower():
            idx = 1
        elif "small" in current_model.lower():
            idx = 2
        elif "large" in current_model.lower():
            idx = 3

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

            custom_model = st.text_input("Custom Model Name (if using custom-api-model)", value=os.getenv("CUSTOM_API_MODEL", ""))

        with col2:
            api_key = st.text_input("API Key (sk-...)", type="password", value=os.getenv("OPENAI_API_KEY", ""))
            base_url = st.text_input("API Base URL (e.g. http://localhost:11434/v1 for Ollama/vLLM)", value=os.getenv("OPENAI_BASE_URL", ""))

        if st.form_submit_button("Save to .env"):
            import dotenv
            # Clean up the display name to just the actual model identifier
            clean_model_name = selected_model.split(" ")[0]
            if clean_model_name == "custom-api-model" and custom_model:
                clean_model_name = custom_model

            # Safely write to physical .env file without destroying other variables
            dotenv_file = dotenv.find_dotenv()
            if not dotenv_file:
                # Fallback if no .env exists yet
                dotenv_file = ".env"
                open(dotenv_file, 'a').close()

            dotenv.set_key(dotenv_file, "EMBEDDING_MODEL", clean_model_name)

            if api_key:
                dotenv.set_key(dotenv_file, "OPENAI_API_KEY", api_key)
            if base_url:
                dotenv.set_key(dotenv_file, "OPENAI_BASE_URL", base_url)
            elif "OPENAI_BASE_URL" in os.environ:
                dotenv.unset_key(dotenv_file, "OPENAI_BASE_URL")

            # Dynamically update the LIVE Python memory so the Search tab updates instantly
            os.environ["EMBEDDING_MODEL"] = clean_model_name
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            if base_url:
                os.environ["OPENAI_BASE_URL"] = base_url
            else:
                os.environ.pop("OPENAI_BASE_URL", None)

            st.toast("Settings Saved! Restarting UI...")
            st.rerun() # Forces Streamlit to instantly reload the app with the new environment variables
