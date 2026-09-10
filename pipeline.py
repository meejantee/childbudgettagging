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
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding, PendingReview, BudgetLineItem

def get_model():
    """Dynamically loads the model based on current os.environ settings."""
    MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    IS_BGE = "bge-m3" in MODEL_NAME.lower()
    IS_OPENAI = "text-embedding" in MODEL_NAME.lower()

    model = None
    openai_client = None

    if IS_OPENAI:
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("WARNING: OPENAI_API_KEY is not set. You will not be able to generate embeddings.")
        else:
            print(f"Connecting to OpenAI API for model: {MODEL_NAME}")
            openai_client = OpenAI(api_key=api_key)
    elif IS_BGE:
        print(f"Loading BGEM3FlagModel: {MODEL_NAME} (this may take a moment...)")
        model = BGEM3FlagModel(MODEL_NAME, use_fp16=True)
    else:
        print(f"Loading standard SentenceTransformer model: {MODEL_NAME} (this may take a moment...)")
        # trust_remote_code=True is often required for new Qwen-based GTE models
        model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    return model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME

def setup_docling_converter() -> DocumentConverter:
    """Configures Docling to explicitly use TableFormer for strict grid parsing."""
    pipeline_options = PdfPipelineOptions(do_table_structure=True)
    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

def extract_chunks_from_docling_result(doc_result, base_page_num=1, model_name="BAAI/bge-m3", is_openai=False) -> List[Dict[str, Any]]:
    """
    Helper to extract and format data from a docling result object using HybridChunker.
    Preserves document hierarchy (headings, table columns) in the chunk text.
    """
    extracted_data = []

    # Initialize HybridChunker
    # Use MODEL_NAME if using HuggingFace models, otherwise fallback to a standard tokenizer for OpenAI
    tokenizer_name = model_name if not is_openai else "sentence-transformers/all-MiniLM-L6-v2"
    chunker = HybridChunker(tokenizer=tokenizer_name)

    # Generate enriched chunks from the full document
    chunk_iter = chunker.chunk(doc_result.document)

    for chunk in chunk_iter:
        # Get bounding box and page from the first provenance item if available
        bbox = None
        page_num = 1
        if chunk.meta.doc_items and len(chunk.meta.doc_items) > 0:
            first_item = chunk.meta.doc_items[0]
            if hasattr(first_item, 'prov') and first_item.prov:
                prov = next(iter(first_item.prov))
                page_num = prov.page_no
                if hasattr(prov, 'bbox') and prov.bbox:
                    bbox = prov.bbox.model_dump()

        # Extract the rich text (which includes contextualized headers/metadata from Docling)
        semantic_string = chunk.text

        if not semantic_string or not semantic_string.strip():
            continue

        # Optional: Attempt to extract numbers for the HITL logic using a simple regex
        # Look for numbers with commas or decimals
        found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\b', semantic_string)

        extracted_data.append({
            "page_number": base_page_num + (page_num - 1),
            "thai_text": semantic_string,
            "numerical_data": found_numbers,
            "bounding_box": bbox,
            "is_table": any([item.label == "table" for item in chunk.meta.doc_items]) if chunk.meta.doc_items else False
        })

    return extracted_data

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, start_page: int, end_page: int, model_name: str, is_openai: bool) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Extracts tables from a specific page range to conserve RAM by creating a temporary PDF.
    Returns: (extracted_chunks, raw_tables_json)"""
    import tempfile
    from PyPDF2 import PdfReader, PdfWriter

    print(f"Converting pages {start_page}-{end_page}...")

    # Create a temporary PDF file for the specific chunk
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_path = temp_pdf.name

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

        # 1. Capture Raw Tables for UI Debugging
        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            df = table.export_to_dataframe()
            raw_tables_data.append({
                "page": start_page + (page_num - 1),
                "table_json": df.to_json(orient="records")
            })

        # 2. Extract Semantic Chunks
        extracted_data = extract_chunks_from_docling_result(doc_result, base_page_num=1, model_name=model_name, is_openai=is_openai)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return extracted_data, raw_tables_data

def process_file(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 50):
    """
    Main pipeline to extract data using docling, embed dense/sparse vectors, and save to DB.
    Automatically handles PDF (with memory-safe batching) and Word documents.
    """
    model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME = get_model()

    db = SessionLocal()
    converter = setup_docling_converter()

    # Check file extension
    _, ext = os.path.splitext(file_path.lower())
    is_pdf = ext == '.pdf'

    # 1. Save Raw Document metadata
    raw_doc = RawDocument(
        filename=os.path.basename(file_path),
        budget_year=budget_year,
        department_name=department,
        document_type=doc_type,
        extracted_data={}, # Can update later if needed
        raw_tables=[] # Will populate this during processing
    )
    db.add(raw_doc)
    db.commit()
    db.refresh(raw_doc)

    total_extracted = 0
    all_raw_tables = []

    if is_pdf:
        # PDF execution path (RAM safe chunking)
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        print(f"PDF detected. Total pages: {total_pages}. Processing in chunks of {chunk_size}...")

        for start_page in range(1, total_pages + 1, chunk_size):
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

        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            df = table.export_to_dataframe()
            all_raw_tables.append({
                "page": page_num,
                "table_json": df.to_json(orient="records")
            })

        extracted_data = extract_chunks_from_docling_result(doc_result, base_page_num=1, model_name=MODEL_NAME, is_openai=IS_OPENAI)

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

    # Heuristic: If it's a table chunk and has large numbers, try to structured it
    # If it fails basic validation, send to HITL PendingReview

    is_table = item.get("is_table", False)

    if is_table and numbers:
        try:
            # Simple heuristic for Thai Budgets: assume the last large number is the budget amount
            # Remove commas and parse
            raw_num_str = numbers[-1].replace(',', '')
            budget_amount = float(raw_num_str)

            # Additional validation: Budget amounts are usually large
            if budget_amount < 1000:
                raise ValueError("Budget amount too low, likely parsed wrong column")

            # Valid structured item!
            structured_item = BudgetLineItem(
                document_id=doc_id,
                fiscal_year=budget_year or 2024, # Fallback
                ministry=department or "Unknown",
                strategic_plan="Extracted Plan", # In production, extract this from chunk metadata
                budget_amount=budget_amount
            )
            db.add(structured_item)
            return True, None # Handled, no pending review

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

    # Not a table or no numbers, just store as normal semantic text chunk for vector search
    return True, None

def save_embeddings_to_db(db, doc_id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year=None, department=None):
    """Helper to generate vectors, run HITL routing, and save to database."""
    texts_to_embed = [item["thai_text"] for item in extracted_data]

    if IS_OPENAI:
        if not openai_client:
             raise ValueError("OpenAI client not initialized. Check OPENAI_API_KEY.")
        # Request batch embeddings from OpenAI
        response = openai_client.embeddings.create(input=texts_to_embed, model=MODEL_NAME)
        dense_vecs = [item.embedding for item in response.data]
        sparse_vecs = [{}] * len(dense_vecs)
    elif IS_BGE:
        # BGE-M3 supports both dense and sparse native outputs
        embeddings = model.encode(texts_to_embed, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense_vecs = embeddings['dense_vecs'].tolist()

        # Cast numpy.float32 to native python float for JSONB serialization
        sparse_vecs = []
        for weight_dict in embeddings['lexical_weights']:
            clean_dict = {str(k): float(v) for k, v in weight_dict.items()}
            sparse_vecs.append(clean_dict)
    else:
        # Standard models (like Qwen) usually only output dense vectors by default via sentence-transformers
        dense_vecs = model.encode(texts_to_embed).tolist()
        sparse_vecs = [{}] * len(dense_vecs) # Empty sparse dict

    for i, item in enumerate(extracted_data):
        global_page = (start_page - 1) + item.get("page_number", 1)

        # 1. Run HITL Validation & Routing
        handled, pending_obj = validate_and_route_item(item, db, doc_id, global_page, budget_year, department)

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
        db.flush() # flush to get ID without full commit yet

        embedding_entry = SemanticEmbedding(
            budget_item_id=budget_item.id,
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
