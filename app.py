import streamlit as st
import pandas as pd
import plotly.express as px
import os
import json
import io
import time
import tempfile
import datetime
from models import SessionLocal, BudgetLineItem, PendingReview, BudgetItem, RawDocument, engine, Base
from search import search_budget_items
from pipeline import process_file
from sqlalchemy import text
import threading

st.set_page_config(page_title="Semantic Policy & Budget Analysis", layout="wide")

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
        self.is_done = False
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
        except BaseException as e:
            self.exception = e
        finally:
            self.is_done = True

# Ensure the database tables exist on startup
@st.cache_resource
def init_db():
    try:
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
        Base.metadata.create_all(bind=engine)
    except Exception as e:
        print(f"Warning: Could not initialize DB tables: {e}")

init_db()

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

            # Initialize session state for synced years if not exists
            if "year_be" not in st.session_state:
                st.session_state.year_be = current_thai_year
            if "year_ce" not in st.session_state:
                st.session_state.year_ce = current_christian_year

            def update_from_be():
                st.session_state.year_ce = st.session_state.year_be - 543

            def update_from_ce():
                st.session_state.year_be = st.session_state.year_ce + 543

            uploaded_file = st.file_uploader("Choose a PDF or DOCX file", type=["pdf", "docx"])

            col1, col2, col3 = st.columns(3)
            with col1:
                # Sub-columns to split the first block in half for the dual year inputs
                sub1, sub2 = st.columns(2)
                with sub1:
                    st.number_input("Budget Year (BE)", min_value=2500, max_value=3500, key="year_be", on_change=update_from_be)
                with sub2:
                    st.number_input("Budget Year (CE)", min_value=1950, max_value=2950, key="year_ce", on_change=update_from_ce)
            with col2:
                ministry = st.text_input("Ministry / Department", value="", placeholder="Ministry or Department")
            with col3:
                doc_type = st.text_input("Document Type", value="Annual Budget Plan")

            chunk_size = st.number_input("Pages per chunk (Save RAM)", min_value=1, max_value=200, value=50)

            submitted = st.button("Review & Start Processing")

            if submitted:
                if uploaded_file is not None:
                    st.session_state.upload_meta = {
                        "budget_year": st.session_state.year_be,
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
        st.info("Pipeline is processing your document in the background. Upload form hidden to prevent duplicates.")

        timer_placeholder = st.empty()

        # Only start the thread if it hasn't been started yet
        if "pipeline_started" not in st.session_state:
            # Save file to a simple persistent uploads directory
            safe_filename = os.path.basename(st.session_state.uploaded_file.name).replace(" ", "_")
            uploads_dir = os.path.join(os.getcwd(), "uploads")
            os.makedirs(uploads_dir, exist_ok=True)
            file_path = os.path.join(uploads_dir, safe_filename)

            with open(file_path, "wb") as f:
                f.write(st.session_state.uploaded_file.getvalue())

            # Start the background pipeline thread
            st.session_state.pipeline_thread = PipelineThread(
                file_path=file_path,
                budget_year=int(st.session_state.upload_meta['budget_year']),
                department=st.session_state.upload_meta['ministry'],
                doc_type=st.session_state.upload_meta['doc_type'],
                chunk_size=int(st.session_state.upload_meta['chunk_size'])
            )
            st.session_state.pipeline_thread.start()

            st.session_state.pipeline_started = True
            st.session_state.file_path = file_path
            st.session_state.start_time = time.time()
            st.session_state.pipeline_done = False

        pipeline_thread = st.session_state.pipeline_thread

        if not pipeline_thread.is_done:
            elapsed = int(time.time() - st.session_state.start_time)
            mins, secs = divmod(elapsed, 60)
            hours, mins = divmod(mins, 60)
            time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"
            timer_placeholder.info(f"⏳ **Processing Time:** {time_str}\n\n*Pipeline is running smoothly. You can freely browse other tabs while you wait!*")

            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=1000, key="timer_refresh")
        else:
            if not st.session_state.get("pipeline_done"):
                st.session_state.end_time = time.time()
                st.session_state.pipeline_done = True

            elapsed = int(st.session_state.end_time - st.session_state.start_time)
            mins, secs = divmod(elapsed, 60)
            hours, mins = divmod(mins, 60)
            time_str = f"{hours:02d}h:{mins:02d}m:{secs:02d}s" if hours > 0 else f"{mins:02d}m:{secs:02d}s"

            if pipeline_thread.success:
                st.success(f"✅ Pipeline completed successfully in {time_str}!")
            else:
                st.error(f"Pipeline failed after {time_str}: {str(pipeline_thread.exception)}")

        # Reset State
        if st.button("Process Another Document"):
            for key in ["processing", "upload_meta", "uploaded_file", "pipeline_started", "pipeline_thread", "start_time", "end_time", "pipeline_done", "file_path"]:
                st.session_state.pop(key, None)
            st.rerun()

with tab1:
    st.header("Search Budget Policies (English or Thai)")

    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input("Enter search query (e.g., 'human trafficking', 'เด็กปฐมวัย')")
    with col2:
        top_k = st.number_input("Max Results to return", min_value=1, max_value=50, value=10)

    # Use a button to trigger search and save it into session state
    if st.button("Search Database", type="primary"):
        if search_query:
            with st.spinner("Searching vectors..."):
                try:
                    # Pass min_score=0.0 to ensure the user always gets their Top K results regardless of mathematical distance
                    st.session_state.search_results = search_budget_items(search_query, top_k=top_k, min_score=0.0)
                    st.session_state.last_search_query = search_query
                except Exception as e:
                    st.error(f"Search Failed. Are you using OpenAI without a valid API key? Error: {e}")
                    st.session_state.search_results = None
        else:
            st.error("Please enter a query.")

    # Render results from session state to prevent them from disappearing on nested button clicks
    if "search_results" in st.session_state and st.session_state.search_results is not None:
        results = st.session_state.search_results
        query = st.session_state.get("last_search_query", search_query)

        if not results:
            st.warning("No matching results found.")
        else:
            st.info("💡 **How this works:** Results are found by matching the *concept* and *meaning* of your words using AI math, not just exact keywords! Scores above 0.25 indicate strong contextual relevance.")
            st.success(f"Found {len(results)} matches!")
            for i, res in enumerate(results):
                # We expect structured rows now
                score = res.get("dense_score", 0)
                page = res.get("page_number", "?")

                # Fetch structured data
                structured_data = res.get("structured_data", [])

                # Title uses first row's plan/amount if available
                title_desc = "Unknown Line"
                if structured_data and len(structured_data) > 0:
                    row = structured_data[0]
                    # Format amount
                    amount = row.get("Amount", 0)
                    amt_str = f"{amount:,.2f}" if isinstance(amount, (int, float)) else str(amount)

                    # Try to find a plan name
                    plan_name = row.get("Project Plan") or row.get("Strategic Plan") or row.get("Master Plan") or "Budget Line"
                    title_desc = f"{plan_name} - {amt_str} THB"

                with st.expander(f"[{score}] {title_desc} (Page {page})"):
                    if structured_data:
                        # Clean empty columns for better UI
                        clean_data = []
                        for d in structured_data:
                            clean_row = {k: v for k, v in d.items() if v is not None and str(v).strip() != ""}
                            if clean_row:
                                clean_data.append(clean_row)

                        st.table(clean_data)

                    highlighted_text = res['thai_text']
                    if query and highlighted_text:
                        highlighted_text = highlighted_text.replace(query, f"<mark style='background-color: yellow;'>{query}</mark>")

                    if highlighted_text:
                        st.markdown(f"**Embedded Context String:**<br> {highlighted_text}", unsafe_allow_html=True)

                    if st.button(f"✨ AI Explain Match", key=f"explain_{i}"):
                        with st.spinner("Asking Frontier Model..."):
                            from search import explain_match
                            # Pass the context string for explanation
                            explanation = explain_match(query, res['thai_text'])
                            st.success(explanation)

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
            st.plotly_chart(fig1, use_container_width=True) # Plotly still accepts this without warning in most versions, but we'll leave it unless it causes issues.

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
            st.dataframe(raw_df) # Streamlit defaults to max width natively now, deprecating use_container_width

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
                    st.dataframe(df)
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

    # Removed st.form to allow real-time interactivity (graying out fields)
    st.markdown("### 1. Vector Search Database (Embedding Model)")
    st.caption("Used to index and search the PDFs mathematically.")

    # Determine current index accurately
    idx = 0
    if os.getenv("CUSTOM_API_MODEL") and "custom" not in current_model.lower() and current_model == os.getenv("CUSTOM_API_MODEL"):
         idx = 4
    elif "custom-api" in current_model.lower():
        idx = 4
    elif "gte-qwen2" in current_model.lower():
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
            index=idx,
            help="Select an existing architecture or choose custom-api-model to define your own OpenAI-compatible endpoint."
        )

        is_local = "BAAI" in selected_model or "Alibaba" in selected_model
        is_custom = "custom-api" in selected_model

        custom_model = st.text_input(
            "Custom Embedding Model Name",
            value=os.getenv("CUSTOM_API_MODEL", "") if is_custom else "",
            disabled=not is_custom,
            help="e.g. nomic-embed-text for Ollama"
        )

    with col2:
        api_key = st.text_input(
            "Embedding API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", "") if not is_local else "",
            disabled=is_local
        )
        base_url = st.text_input(
            "Embedding API Base URL",
            value=os.getenv("OPENAI_BASE_URL", "") if not is_local else "",
            disabled=is_local,
            help="e.g. http://localhost:11434/v1 for Ollama"
        )
        hf_token = st.text_input(
            "Hugging Face Token (Read Only)",
            type="password",
            value=os.getenv("HF_TOKEN", "") if is_local else "",
            disabled=not is_local,
            help="Required for faster local model downloads without rate limits"
        )

    st.markdown("---")
    st.markdown("### 2. Explainability & Analysis (Frontier Chat Model)")
    st.caption("Used to read database search results and explain them to the user.")

    chat_col1, chat_col2 = st.columns(2)
    with chat_col1:
        chat_model = st.text_input("Chat Model Name", value=os.getenv("CHAT_MODEL_NAME", "gpt-4o-mini"), help="e.g. nvidia/nemotron-3.5-lightning:free or gpt-4o")
        chat_base_url = st.text_input("Chat API Base URL", value=os.getenv("CHAT_BASE_URL", ""), help="e.g. https://openrouter.ai/api/v1")
    with chat_col2:
        chat_api_key = st.text_input("Chat API Key", type="password", value=os.getenv("CHAT_API_KEY", ""), help="Your OpenRouter or OpenAI Key")

    st.markdown("---")
    st.markdown("### 3. PDF Processing Engine")
    st.caption("Choose between Local processing (Docling) or Cloud processing (LlamaParse - faster, requires API key).")

    current_engine = os.getenv("EXTRACTION_ENGINE", "docling").lower()
    engine_idx = 1 if current_engine == "llamaparse" else 0

    extraction_engine = st.selectbox(
        "Extraction Engine",
        ["Docling (Local - Free/Unlimited)", "LlamaParse (Cloud - Fast / 1000 pages free daily)"],
        index=engine_idx
    )

    is_docling = "Docling" in extraction_engine
    is_llama = "LlamaParse" in extraction_engine

    docling_col, llama_col = st.columns(2)
    with docling_col:
        current_docling_mode = os.getenv("DOCLING_MODE", "accurate").lower()
        mode_idx = 1 if current_docling_mode == "fast" else 0
        docling_mode = st.selectbox(
            "Docling Mode (If using Docling)",
            ["Accurate (Default, deep learning vision models)", "Fast (Heuristics, better for 100+ pages)"],
            index=mode_idx,
            disabled=not is_docling
        )
    with llama_col:
        llama_cloud_api_key = st.text_input(
            "LlamaCloud API Key",
            type="password",
            value=os.getenv("LLAMA_CLOUD_API_KEY", "") if is_llama else "",
            disabled=not is_llama,
            help="Get it at cloud.llamaindex.ai"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Save Settings to .env", type="primary"):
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

            # If the user selected custom-api-model but we don't have an environment variable to store the text input itself permanently across UI reloads,
            # we should add one so it repopulates next time.
            if selected_model.startswith("custom-api"):
                dotenv.set_key(dotenv_file, "CUSTOM_API_MODEL", custom_model)

            if api_key:
                dotenv.set_key(dotenv_file, "OPENAI_API_KEY", api_key)
            if base_url:
                dotenv.set_key(dotenv_file, "OPENAI_BASE_URL", base_url)
            elif "OPENAI_BASE_URL" in os.environ:
                dotenv.unset_key(dotenv_file, "OPENAI_BASE_URL")

            if chat_model:
                dotenv.set_key(dotenv_file, "CHAT_MODEL_NAME", chat_model)
            if chat_base_url:
                dotenv.set_key(dotenv_file, "CHAT_BASE_URL", chat_base_url)
            elif "CHAT_BASE_URL" in os.environ:
                dotenv.unset_key(dotenv_file, "CHAT_BASE_URL")
            if chat_api_key:
                dotenv.set_key(dotenv_file, "CHAT_API_KEY", chat_api_key)

            if hf_token:
                dotenv.set_key(dotenv_file, "HF_TOKEN", hf_token)

            selected_engine = "llamaparse" if "LlamaParse" in extraction_engine else "docling"
            dotenv.set_key(dotenv_file, "EXTRACTION_ENGINE", selected_engine)

            if llama_cloud_api_key:
                dotenv.set_key(dotenv_file, "LLAMA_CLOUD_API_KEY", llama_cloud_api_key)

            selected_docling = "fast" if "Fast" in docling_mode else "accurate"
            dotenv.set_key(dotenv_file, "DOCLING_MODE", selected_docling)

            # Dynamically update the LIVE Python memory so the Search tab updates instantly
            os.environ["EMBEDDING_MODEL"] = clean_model_name
            os.environ["EXTRACTION_ENGINE"] = selected_engine
            os.environ["DOCLING_MODE"] = selected_docling
            if llama_cloud_api_key:
                os.environ["LLAMA_CLOUD_API_KEY"] = llama_cloud_api_key
            if hf_token:
                os.environ["HF_TOKEN"] = hf_token
            if api_key:
                os.environ["OPENAI_API_KEY"] = api_key
            if base_url:
                os.environ["OPENAI_BASE_URL"] = base_url
            else:
                os.environ.pop("OPENAI_BASE_URL", None)

            os.environ["CHAT_MODEL_NAME"] = chat_model
            if chat_base_url:
                os.environ["CHAT_BASE_URL"] = chat_base_url
            else:
                os.environ.pop("CHAT_BASE_URL", None)
            if chat_api_key:
                os.environ["CHAT_API_KEY"] = chat_api_key

            st.toast("Settings Saved! Restarting UI...")
            st.rerun() # Forces Streamlit to instantly reload the app with the new environment variables
