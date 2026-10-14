import os
import gc
from typing import List, Dict, Any
import re
import pandas as pd
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.chunking import HybridChunker
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import SentenceTransformer
from pythainlp.util import normalize as thai_normalize
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding, PendingReview, BudgetLineItem

def get_model():
    """Dynamically loads the model based on current os.environ settings."""
    MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    IS_BGE = "bge-m3" in MODEL_NAME.lower()
    # Check if the model is an API (OpenAI compatible) either by name or if a base URL is provided
    IS_OPENAI_COMPATIBLE = "text-embedding" in MODEL_NAME.lower() or os.getenv("OPENAI_BASE_URL") is not None

    model = None
    openai_client = None

    if IS_OPENAI_COMPATIBLE:
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        # If no key but using a custom endpoint (like Ollama), use a dummy key
        if not api_key and base_url:
            api_key = "dummy-key-for-local"

        if not api_key:
            print("WARNING: OPENAI_API_KEY is not set. You will not be able to generate embeddings.")
        else:
            print(f"Connecting to OpenAI-compatible API for model: {MODEL_NAME}")
            client_args = {"api_key": api_key}
            if base_url:
                print(f"Using Custom Base URL: {base_url}")
                client_args["base_url"] = base_url

            openai_client = OpenAI(**client_args)
    elif IS_BGE:
        print(f"Loading BGEM3FlagModel: {MODEL_NAME} (this may take a moment...)")
        model = BGEM3FlagModel(MODEL_NAME, use_fp16=True)
    else:
        print(f"Loading standard SentenceTransformer model: {MODEL_NAME} (this may take a moment...)")
        # trust_remote_code=True is often required for new Qwen-based GTE models
        model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    return model, IS_BGE, IS_OPENAI_COMPATIBLE, openai_client, MODEL_NAME

def setup_docling_converter() -> DocumentConverter:
    """Configures Docling to explicitly use TableFormer for strict grid parsing."""
    pipeline_options = PdfPipelineOptions(do_table_structure=True)

    # Read DOCLING_MODE from environment, default to accurate
    import os
    docling_mode_str = os.getenv("DOCLING_MODE", "accurate").lower()

    if docling_mode_str == "fast":
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
        print("Initialized Docling TableFormer in FAST mode.")
    else:
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
        print("Initialized Docling TableFormer in ACCURATE mode.")

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

def extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=1, model_name="BAAI/bge-m3", is_openai=False) -> List[Dict[str, Any]]:
    """
    Helper to extract and format data from a docling result object using HybridChunker.
    Preserves document hierarchy (headings, table columns) in the chunk text.
    """
    extracted_data = []

    # Initialize HybridChunker
    # Use MODEL_NAME if using HuggingFace models, otherwise fallback to a standard tokenizer for OpenAI
    tokenizer_name = model_name if not is_openai else "sentence-transformers/all-MiniLM-L6-v2"
    chunker = HybridChunker(tokenizer=tokenizer_name)

    # Capture Page-Level Metadata Context (e.g. Unit: Millions of Baht)
    # This solves the issue of floating text outside the bounding boxes of the tables.
    page_contexts = {}
    for text_item in doc_result.document.texts:
        if "หน่วย" in text_item.text or "ล้านบาท" in text_item.text:
            prov = next(iter(text_item.prov)) if text_item.prov else None
            if prov:
                page_contexts[prov.page_no] = text_item.text.strip()

    # Generate enriched chunks from the full document
    chunk_iter = chunker.chunk(doc_result.document)

    for chunk in chunk_iter:
        # Get bounding box and page from the first provenance item if available
        bbox = None
        page_num = 1
        is_table = False
        table_ref = None

        if chunk.meta.doc_items and len(chunk.meta.doc_items) > 0:
            first_item = chunk.meta.doc_items[0]
            if hasattr(first_item, 'prov') and first_item.prov:
                prov = next(iter(first_item.prov))
                page_num = prov.page_no
                if hasattr(prov, 'bbox') and prov.bbox:
                    bbox = prov.bbox.model_dump()

            for item in chunk.meta.doc_items:
                if item.label == "table":
                    is_table = True
                    # Grab a reference point to uniquely map this chunk to our cleaned dataframe map
                    # We can use the item's self ID if available, or just its bbox hash
                    if hasattr(item, 'get_ref'):
                        table_ref = item.get_ref().cref
                    break

        has_million_modifier = False
        if is_table and table_ref in raw_tables_map:
            table_metadata = raw_tables_map[table_ref]
            df = table_metadata["df"]
            has_million_modifier = table_metadata.get("has_million_modifier", False)

            # Iterate through rows and create enriched context for each
            for index, row in df.iterrows():
                row_items = []
                for col in df.columns:
                    val = str(row[col]).strip()
                    if val and val != "None":
                        row_items.append(f"{col}: {val}")

                if not row_items:
                    continue

                semantic_string = " | ".join(row_items)
                semantic_string = thai_normalize(semantic_string)

                if page_num in page_contexts:
                    semantic_string += f" | บริบทหน้า: {page_contexts[page_num]}"

                found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

                # Add row data to extracted_data
                row_data = row.to_dict()
                extracted_data.append({
                    "page_number": base_page_num + (page_num - 1),
                    "thai_text": semantic_string,
                    "numerical_data": found_numbers,
                    "bounding_box": bbox,
                    "is_table": is_table,
                    "has_million_modifier": has_million_modifier,
                    "row_data": row_data # Store structured data
                })
        else:
            # Extract the rich text (which includes contextualized headers/metadata from Docling)
            # Apply PyThaiNLP to fix floating vowels and tone marks often corrupted in PDFs
            semantic_string = thai_normalize(chunk.text)

            # Inject Page-Level Context if available (e.g., "หน่วยล้านบาท")
            if page_num in page_contexts:
                semantic_string += f"\n| บริบทหน้า: {page_contexts[page_num]}"

            if not semantic_string or not semantic_string.strip():
                continue

            # Optional: Attempt to extract numbers for the HITL logic using a simple regex
            # Look for numbers with commas, decimals, or scientific notation (e.g. 2.4e+08)
            found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

            extracted_data.append({
                "page_number": base_page_num + (page_num - 1),
                "thai_text": semantic_string,
                "numerical_data": found_numbers,
                "bounding_box": bbox,
                "is_table": is_table,
                "has_million_modifier": has_million_modifier,
                "row_data": None
            })

    return extracted_data

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, start_page: int, end_page: int, model_name: str, is_openai: bool) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extracts tables from a specific page range to conserve RAM by creating a temporary PDF.
    Returns: (extracted_chunks, raw_tables_json)"""
    import tempfile
    from PyPDF2 import PdfReader, PdfWriter

    print(f"Converting pages {start_page}-{end_page}...")

    # Save temporary chunks to the local uploads directory to completely avoid Windows AppData Tempfile locks
    import uuid
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, f"chunk_{uuid.uuid4().hex}.pdf")

    extracted_data = []
    raw_tables_data = []
    try:
        reader = PdfReader(file_path)
        writer = PdfWriter()

        # PyPDF2 is 0-indexed, while our start_page is 1-indexed
        for i in range(start_page - 1, end_page):
            if i < len(reader.pages):
                writer.add_page(reader.pages[i])

        with open(temp_path, "wb") as f_out:
            writer.write(f_out)

        # Convert the chunked temporary PDF
        doc_result = converter.convert(temp_path)

        raw_tables_map = {}
        # 1. Capture and Normalize Raw Tables for UI Debugging & Extraction
        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            df = table.export_to_dataframe()

            # Check if this table has a "Million Baht" unit modifier anywhere in its raw HTML representation
            table_raw_html = table.export_to_html()
            has_million_modifier = "ล้านบาท" in table_raw_html.replace(" ", "") or "หน่วย:ล้าน" in table_raw_html.replace(" ", "") or "หน่วยล้าน" in table_raw_html.replace(" ", "")

            # Post-Processing: Fix the "smashed newline" issue
            # If cells contain "\n", they are likely visually distinct rows merged by Docling's bounding box
            # We explode these to prevent "90 -" style squashing.

            # 1. Convert cells with newlines into lists (preserving NaNs)
            import re
            def smart_split_cell(x):
                if pd.isna(x):
                    return x
                val = str(x).strip()
                if val == "-":
                    return x

                # We join newlines first so that mashed text block is treated linearly,
                # then we rely strictly on the dash as the cue for a new item.
                val_no_nl = val.replace('\n', ' ')
                bullet_pattern = r'(?:^|\s)-\s+'

                # If there are bullet points, prioritize splitting by them
                if len(re.findall(bullet_pattern, val_no_nl)) > 0:
                    parts = re.split(bullet_pattern, val_no_nl)
                    clean_parts = [p.strip() for p in parts if p.strip()]
                    if len(clean_parts) > 1:
                        return ["- " + p for p in clean_parts]

                # If no bullets, fallback to splitting by newline
                if '\n' in val:
                    # Filter out empty strings after splitting by newline to prevent misalignment
                    parts = [v.strip() for v in val.split('\n') if v.strip()]
                    if len(parts) > 1:
                        return parts
                    elif len(parts) == 1:
                        return parts[0]
                    else:
                        return np.nan

                # Smashed repeated words (e.g. "ร้อยละ ร้อยละ")
                words = val.split()
                if len(words) == 2 and words[0] == words[1]:
                    return [words[0], words[1]]

                # Smashed numbers/dashes (e.g. "90 -", "90 60", "- 4")
                num_dash_spaced = r'^([\d\.\-]+\s+)+[\d\.\-]+$'
                if re.match(num_dash_spaced, val):
                    return [v for v in val.split(' ') if v]

                return x

            for col in df.columns:
                df[col] = df[col].apply(smart_split_cell)

            # 2. Helper function to pad lists in a row to the same max length so Pandas can safely explode them
            import numpy as np
            def pad_row_lists(row):
                max_len = 1
                for val in row:
                    if isinstance(val, list):
                        max_len = max(max_len, len(val))
                padded_row = []
                for val in row:
                    if isinstance(val, list):
                        padded_row.append(val + [np.nan] * (max_len - len(val)))
                    else:
                        padded_row.append([val] * max_len)
                return pd.Series(padded_row, index=row.index)

            # 3. Apply padding and explode lists into separate rows
            df = df.apply(pad_row_lists, axis=1)
            df = df.explode(list(df.columns)).reset_index(drop=True)

            # 4. Smart Auto-Fill has been removed to prevent phantom data duplication
            # across intentionally empty cells created by explode.

            # Replace NaNs with empty strings to prevent "None" from displaying in the UI
            df = df.replace({np.nan: ""})

            raw_tables_data.append({
                "page": start_page + (page_num - 1),
                "table_json": df.to_json(orient="records"),
                "table_html": table.export_to_html()
            })

            if hasattr(table, 'get_ref'):
                # Deduplicate identical rows caused by padding explosion to prevent redundant DB entries
                df_dedup = df.drop_duplicates()
                raw_tables_map[table.get_ref().cref] = {
                    "df": df_dedup,
                    "has_million_modifier": has_million_modifier
                }

        # 2. Extract Semantic Chunks from the now-cleaned Docling object
        extracted_data = extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=1, model_name=model_name, is_openai=is_openai)

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"Warning: Could not remove temporary chunk file {temp_path}: {e}")

    return extracted_data, raw_tables_data

def extract_with_llamaparse(file_path: str) -> List[Dict[str, Any]]:
    """Extracts tables and text using LlamaParse API."""
    import os
    import re
    from llama_parse import LlamaParse
    import pandas as pd
    from io import StringIO
    from pythainlp.util import normalize as thai_normalize

    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError("LLAMA_CLOUD_API_KEY is not set but LlamaParse is selected as the extraction engine.")

    print("Uploading file to LlamaParse...")
    parser = LlamaParse(
        api_key=api_key,
        result_type="markdown",
        verbose=True
    )

    # LlamaParse returns a list of Document objects
    documents = parser.load_data(file_path)

    if not documents:
        print("LlamaParse returned no documents.")
        return []

    extracted_data = []

    for doc in documents:
        # We don't get page-by-page bounding boxes easily from LlamaParse's default markdown out
        # but we can parse the markdown tables it provides.
        text = doc.text

        # Simple heuristic to split text blocks by headers or tables
        # Look for markdown tables
        table_pattern = r'(\|.*?\|\n\|[-| :]+\|\n(?:\|.*?\|\n)+)'
        tables = re.findall(table_pattern, text)

        for table_md in tables:
            try:
                # Convert markdown table to pandas
                df = pd.read_csv(StringIO(table_md), sep='|').dropna(how='all', axis=1).dropna(how='all', axis=0)

                # Clean up column names from markdown artifacts
                df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]

                # Iterate rows similar to docling
                for index, row in df.iterrows():
                    row_items = []
                    for col in df.columns:
                        if "Unnamed" in str(col): continue
                        val = str(row[col]).strip()
                        if val and val != "None" and val != "nan" and not set(val).issubset({'-', ' '}):
                            row_items.append(f"{col}: {val}")

                    if not row_items:
                        continue

                    semantic_string = " | ".join(row_items)
                    semantic_string = thai_normalize(semantic_string)

                    found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

                    extracted_data.append({
                        "page_number": 1, # LlamaParse markdown strips page numbers often, fallback to 1
                        "thai_text": semantic_string,
                        "numerical_data": found_numbers,
                        "bounding_box": None,
                        "is_table": True,
                        "has_million_modifier": False,
                        "row_data": row.to_dict()
                    })
            except Exception as e:
                print(f"Failed to parse a LlamaParse table: {e}")

    return extracted_data

def process_file(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 50, stop_event=None):
    """
    Main pipeline to extract data using docling, embed dense/sparse vectors, and save to DB.
    Automatically handles PDF (with memory-safe batching) and Word documents.
    Supports resuming interrupted PDF processing via filename matching.
    """
    model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME = get_model()

    db = SessionLocal()

    extraction_engine = os.getenv("EXTRACTION_ENGINE", "docling").lower()
    if extraction_engine == "docling":
        converter = setup_docling_converter()

    # Check file extension
    filename = os.path.basename(file_path)
    _, ext = os.path.splitext(filename.lower())
    is_pdf = ext == '.pdf'

    # 1. Check for existing document to resume
    existing_doc = db.query(RawDocument).filter(RawDocument.filename == filename).first()

    resume_start_page = 1

    if existing_doc and is_pdf:
        raw_doc = existing_doc
        print(f"Found existing document: {filename}. Checking progress...")

        # Find the max page processed so far for this document
        from sqlalchemy import func
        max_page = db.query(func.max(BudgetItem.page_number)).filter(BudgetItem.document_id == raw_doc.id).scalar()

        if max_page:
            from PyPDF2 import PdfReader
            total_pages_check = len(PdfReader(file_path).pages)

            if max_page >= total_pages_check:
                resume_start_page = max_page + 1 # Triggers the "fully processed" exit condition below
            else:
                completed_chunks = max_page // chunk_size
                resume_start_page = (completed_chunks * chunk_size) + 1
            print(f"Resuming processing from page {resume_start_page}...")
        else:
            print("No extracted items found. Starting from page 1.")

        all_raw_tables = raw_doc.raw_tables or []
    else:
        # Save new Raw Document metadata
        raw_doc = RawDocument(
            filename=filename,
            budget_year=budget_year,
            department_name=department,
            document_type=doc_type,
            extracted_data={},
            raw_tables=[]
        )
        db.add(raw_doc)
        db.commit()
        db.refresh(raw_doc)
        all_raw_tables = []

    total_extracted = 0

    if extraction_engine == "llamaparse":
        print(f"Using LlamaParse to process {filename} in the cloud...")
        extracted_data = extract_with_llamaparse(file_path)

        if extracted_data:
            print(f"Extracted {len(extracted_data)} rows via LlamaParse. Generating embeddings...")
            save_embeddings_to_db(db, raw_doc.id, extracted_data, 1, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
            total_extracted += len(extracted_data)

    elif is_pdf:
        # PDF execution path (RAM safe chunking)
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        print(f"PDF detected. Total pages: {total_pages}. Processing in chunks of {chunk_size}...")

        if resume_start_page > total_pages:
            print("Document has already been fully processed. Exiting.")
            db.close()
            return

        for start_page in range(resume_start_page, total_pages + 1, chunk_size):
            if stop_event and stop_event.is_set():
                print(f"Pipeline stop requested. Halting at page {start_page - 1}.")
                break

            end_page = min(start_page + chunk_size - 1, total_pages)

            extracted_data, raw_tables = extract_tables_from_batch(converter, file_path, start_page, end_page, MODEL_NAME, IS_OPENAI)
            all_raw_tables.extend(raw_tables)

            if not extracted_data:
                continue

            print(f"Extracted {len(extracted_data)} rows from pages {start_page}-{end_page}. Generating embeddings...")

            # Pass start_page to offset the local page numbers inside the chunk
            save_embeddings_to_db(db, raw_doc.id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
            total_extracted += len(extracted_data)

            gc.collect()

    else:
        # Non-PDF execution path (e.g., Word Docs, Excel) processed directly by docling in one go
        print(f"Non-PDF document detected ({ext}). Processing full document at once...")
        doc_result = converter.convert(file_path)

        raw_tables_map = {}
        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            df = table.export_to_dataframe()

            # Check if this table has a "Million Baht" unit modifier anywhere in its raw HTML representation
            table_raw_html = table.export_to_html()
            has_million_modifier = "ล้านบาท" in table_raw_html.replace(" ", "") or "หน่วย:ล้าน" in table_raw_html.replace(" ", "") or "หน่วยล้าน" in table_raw_html.replace(" ", "")

            # Post-Processing: Fix the "smashed newline" issue
            # 1. Convert cells with newlines into lists (preserving NaNs)
            import re
            def smart_split_cell(x):
                if pd.isna(x):
                    return x
                val = str(x).strip()
                if val == "-":
                    return x

                # We join newlines first so that mashed text block is treated linearly,
                # then we rely strictly on the dash as the cue for a new item.
                val_no_nl = val.replace('\n', ' ')
                bullet_pattern = r'(?:^|\s)-\s+'

                # If there are bullet points, prioritize splitting by them
                if len(re.findall(bullet_pattern, val_no_nl)) > 0:
                    parts = re.split(bullet_pattern, val_no_nl)
                    clean_parts = [p.strip() for p in parts if p.strip()]
                    if len(clean_parts) > 1:
                        return ["- " + p for p in clean_parts]

                # If no bullets, fallback to splitting by newline
                if '\n' in val:
                    # Filter out empty strings after splitting by newline to prevent misalignment
                    parts = [v.strip() for v in val.split('\n') if v.strip()]
                    if len(parts) > 1:
                        return parts
                    elif len(parts) == 1:
                        return parts[0]
                    else:
                        return np.nan

                # Smashed repeated words (e.g. "ร้อยละ ร้อยละ")
                words = val.split()
                if len(words) == 2 and words[0] == words[1]:
                    return [words[0], words[1]]

                # Smashed numbers/dashes (e.g. "90 -", "90 60", "- 4")
                num_dash_spaced = r'^([\d\.\-]+\s+)+[\d\.\-]+$'
                if re.match(num_dash_spaced, val):
                    return [v for v in val.split(' ') if v]

                return x

            for col in df.columns:
                df[col] = df[col].apply(smart_split_cell)

            # 2. Helper function to pad lists in a row to the same max length so Pandas can safely explode them
            import numpy as np
            def pad_row_lists(row):
                max_len = 1
                for val in row:
                    if isinstance(val, list):
                        max_len = max(max_len, len(val))
                padded_row = []
                for val in row:
                    if isinstance(val, list):
                        padded_row.append(val + [np.nan] * (max_len - len(val)))
                    else:
                        padded_row.append([val] * max_len)
                return pd.Series(padded_row, index=row.index)

            # 3. Apply padding and explode lists into separate rows
            df = df.apply(pad_row_lists, axis=1)
            df = df.explode(list(df.columns)).reset_index(drop=True)

            # 4. Smart Auto-Fill has been removed to prevent phantom data duplication
            # across intentionally empty cells created by explode.

            # Replace NaNs with empty strings to prevent "None" from displaying in the UI
            df = df.replace({np.nan: ""})

            all_raw_tables.append({
                "page": page_num,
                "table_json": df.to_json(orient="records"),
                "table_html": table.export_to_html()
            })

            if hasattr(table, 'get_ref'):
                # Deduplicate identical rows caused by padding explosion to prevent redundant DB entries
                df_dedup = df.drop_duplicates()
                raw_tables_map[table.get_ref().cref] = {
                    "df": df_dedup,
                    "has_million_modifier": has_million_modifier
                }

        extracted_data = extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=1, model_name=MODEL_NAME, is_openai=IS_OPENAI)

        if extracted_data:
            print(f"Extracted {len(extracted_data)} chunks. Generating dense and sparse embeddings...")
            save_embeddings_to_db(db, raw_doc.id, extracted_data, 1, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
            total_extracted += len(extracted_data)

        gc.collect()

    # Save the captured raw tables back to the document metadata for UI debugging
    raw_doc.raw_tables = all_raw_tables
    db.commit()

    print(f"Pipeline completed successfully. {total_extracted} total rows saved to DB.")
    db.close()

def validate_and_route_item(item, db, doc_id, global_page, budget_year, department):
    """
    HITL Validation Logic: Checks if the chunk looks like a valid budget line.
    Routes to BudgetLineItem, PendingReview, or BudgetItem.
    """
    thai_text = item["thai_text"]
    numbers = item.get("numerical_data", [])

    is_table = item.get("is_table", False)
    row_data = item.get("row_data")

    if is_table and row_data and numbers:
        try:
            # Look for the last number as the budget amount
            raw_num_str = numbers[-1].replace(',', '')
            raw_budget_val = float(raw_num_str)

            multiplier = 1.0
            text_lower = thai_text.replace(" ", "")

            if item.get("has_million_modifier", False) or "ล้านบาท" in text_lower or "หน่วย:ล้าน" in text_lower or "หน่วยล้าน" in text_lower:
                multiplier = 1000000.0

            budget_amount = raw_budget_val * multiplier

            if budget_amount < 1000:
                raise ValueError(f"Calculated budget amount ({budget_amount}) too low, likely parsed wrong column")

            # Extract hierarchy from columns if possible
            # Map common column names to our schema
            master_plan = None
            strategic_plan = None
            project_plan = None

            for k, v in row_data.items():
                k_lower = str(k).lower()
                v_str = str(v).strip() if v else ""

                if not v_str or v_str == "None" or v_str == "nan":
                    continue

                if "แผนแม่บท" in k_lower or "master" in k_lower:
                    master_plan = v_str
                elif "ยุทธศาสตร์" in k_lower or "strategic" in k_lower:
                    strategic_plan = v_str
                elif "แผนงาน" in k_lower or "โครงการ" in k_lower or "project" in k_lower:
                    project_plan = v_str

            # Create structured item
            structured_item = BudgetLineItem(
                document_id=doc_id,
                page_number=global_page,
                fiscal_year=budget_year or 2024,
                ministry=department or "Unknown",
                national_strategy=None,  # Or parse if you find it
                master_plan=master_plan,
                strategic_plan=strategic_plan,
                project_plan=project_plan,
                budget_amount=budget_amount,
                enriched_context=thai_text
            )
            db.add(structured_item)
            return True, structured_item

        except Exception as e:
            # Failed validation - Send to HITL Queue
            pending = PendingReview(
                document_id=doc_id,
                page_number=global_page,
                raw_text=thai_text,
                extracted_numbers=numbers,
                reason=f"Validation failed: {str(e)}"
            )
            db.add(pending)
            return False, pending

    # Not a table or no numbers, store as BudgetLineItem but with less structure (fallback)
    # This allows it to be embedded and searched still.
    fallback_item = BudgetLineItem(
        document_id=doc_id,
        page_number=global_page,
        fiscal_year=budget_year or 2024,
        ministry=department or "Unknown",
        budget_amount=0.0,
        enriched_context=thai_text
    )
    db.add(fallback_item)
    return True, fallback_item

def save_embeddings_to_db(db, doc_id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year=None, department=None):
    """Helper to generate vectors, run HITL routing, and save to database."""

    # 1. Truncate texts to prevent Token indices sequence length > 512 warnings and OOM crashes
    # Thai characters take up roughly 1-2 tokens per character depending on the tokenizer.
    # 2000 characters is a very safe limit for 512 token windows.
    texts_to_embed = [item["thai_text"][:2000] for item in extracted_data]

    # Update the original data array so what is saved to the DB matches what was embedded
    for i, item in enumerate(extracted_data):
        item["thai_text"] = texts_to_embed[i]

    if IS_OPENAI:
        if not openai_client:
             raise ValueError("OpenAI client not initialized. Check OPENAI_API_KEY.")
        # Request batch embeddings from OpenAI
        # Some custom APIs like OpenRouter or vLLM have lower batch limits (e.g. 256) than official OpenAI.
        # We batch our requests into chunks of 100 to be safe and avoid 400 errors.
        batch_size = 100
        dense_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            response = openai_client.embeddings.create(input=batch, model=MODEL_NAME)
            dense_vecs.extend([item.embedding for item in response.data])

        sparse_vecs = [{}] * len(dense_vecs)
    elif IS_BGE:
        # BGE-M3 supports both dense and sparse native outputs
        # Add manual batching for local models to prevent ConnectionResetError on large documents
        batch_size = 100
        dense_vecs = []
        sparse_vecs = []

        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            embeddings = model.encode(batch, return_dense=True, return_sparse=True, return_colbert_vecs=False)
            dense_vecs.extend(embeddings['dense_vecs'].tolist())

            for weight_dict in embeddings['lexical_weights']:
                clean_dict = {str(k): float(v) for k, v in weight_dict.items()}
                sparse_vecs.append(clean_dict)
    else:
        # Standard models (like Qwen) usually only output dense vectors by default via sentence-transformers
        batch_size = 100
        dense_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            batch_dense = model.encode(batch).tolist()
            dense_vecs.extend(batch_dense)

        sparse_vecs = [{}] * len(dense_vecs) # Empty sparse dict

    for i, item in enumerate(extracted_data):
        global_page = (start_page - 1) + item.get("page_number", 1)

        # 1. Run HITL Validation & Routing
        handled, created_item = validate_and_route_item(item, db, doc_id, global_page, budget_year, department)

        # 2. Save base BudgetItem and Embeddings regardless (so it's searchable)
        # Note: In strict production, you might not embed pending items until reviewed,
        # but for this pipeline we'll make them searchable but flagged.
        budget_item = BudgetItem(
            document_id=doc_id,
            page_number=global_page,
            bounding_box=item.get("bounding_box"),
            thai_text=item["thai_text"],
            numerical_data=item.get("numerical_data", [])
        )
        db.add(budget_item)

        if handled and isinstance(created_item, BudgetLineItem):
            db.flush() # flush to get ID without full commit yet

            embedding_entry = SemanticEmbedding(
                budget_line_item_id=created_item.id,
                vector=dense_vecs[i],
                sparse_weights=sparse_vecs[i] # Store the lexical weights in JSONB
            )
            db.add(embedding_entry)

    db.commit()
    if not IS_OPENAI:
        del texts_to_embed, embeddings, dense_vecs, sparse_vecs

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process a Thai Budget Document (PDF/Word) using Docling and save dense/sparse embeddings to pgvector.")
    parser.add_argument("file_path", type=str, help="The path to the Document (PDF or docx) to process")
    parser.add_argument("--year", type=int, default=None, help="The budget year (optional)")
    parser.add_argument("--department", type=str, default=None, help="The department name (optional)")
    parser.add_argument("--type", type=str, default=None, help="The document type (optional)")
    parser.add_argument("--chunk_size", type=int, default=50, help="Number of pages to process at once to save RAM")

    args = parser.parse_args()

    # Interactive Prompts for missing metadata
    budget_year = args.year
    if budget_year is None:
        year_input = input("Please enter the Budget Year (e.g., 2024 or 2567), or press Enter to skip: ").strip()
        if year_input.isdigit():
            budget_year = int(year_input)

    department = args.department
    if not department:
        dept_input = input("Please enter the Ministry/Department name, or press Enter to skip: ").strip()
        if dept_input:
            department = dept_input

    doc_type = args.type
    if not doc_type:
        type_input = input("Please enter the Document Type (e.g., Plan, Report), or press Enter to skip: ").strip()
        if type_input:
            doc_type = type_input

    print("\nStarting pipeline with the following metadata:")
    print(f"- Year: {budget_year or 'Not provided'}")
    print(f"- Department: {department or 'Not provided'}")
    print(f"- Type: {doc_type or 'Not provided'}\n")

    process_file(args.file_path, budget_year=budget_year, department=department, doc_type=doc_type, chunk_size=args.chunk_size)
