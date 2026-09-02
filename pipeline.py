import os
import gc
from typing import List, Dict, Any
import pandas as pd
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from FlagEmbedding import BGEM3FlagModel
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding

# Load the advanced BGE-M3 model capable of extracting dense and sparse vectors
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
print(f"Loading BGEM3FlagModel: {MODEL_NAME} (this may take a moment...)")
# use_fp16=True helps conserve memory on local machines if GPU/CPU allows
model = BGEM3FlagModel(MODEL_NAME, use_fp16=True)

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

def extract_tables_from_docling_result(doc_result, base_page_num=1) -> List[Dict[str, Any]]:
    """Helper to extract and format tables from a docling result object."""
    extracted_data = []

    # Iterate over native tables found by docling
    for table in doc_result.document.tables:
        page_num = next(iter(table.prov)).page_no if table.prov else 1
        bbox = next(iter(table.prov)).bbox.model_dump() if table.prov and next(iter(table.prov)).bbox else None

        # Convert table to pandas DataFrame
        df = table.export_to_dataframe()

        # Forward fill hierarchical columns (common in Thai government budgets where categories span multiple rows)
        df.ffill(inplace=True)

        for index, row in df.iterrows():
            # Convert the row into a structured semantic string
            # e.g., "Category: Health | Program: Nutrition | Budget: 50000"
            row_items = [f"{col}: {val}" for col, val in row.items() if pd.notna(col) and pd.notna(val) and str(val).strip()]
            semantic_string = " | ".join(row_items)

            if not semantic_string.strip():
                continue

            extracted_data.append({
                "page_number": base_page_num + (page_num - 1),
                "thai_text": semantic_string,
                "numerical_data": [], # We rely on semantic_string for now
                "bounding_box": bbox
            })

    return extracted_data

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, start_page: int, end_page: int) -> List[Dict[str, Any]]:
    """Extracts tables from a specific page range to conserve RAM by creating a temporary PDF."""
    import tempfile
    from PyPDF2 import PdfReader, PdfWriter

    print(f"Converting pages {start_page}-{end_page}...")

    # Create a temporary PDF file for the specific chunk
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_pdf:
        temp_path = temp_pdf.name

    extracted_data = []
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
        extracted_data = extract_tables_from_docling_result(doc_result, base_page_num=1)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

    return extracted_data

def process_file(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 50):
    """
    Main pipeline to extract data using docling, embed dense/sparse vectors, and save to DB.
    Automatically handles PDF (with memory-safe batching) and Word documents.
    """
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
        extracted_data={} # Can update later if needed
    )
    db.add(raw_doc)
    db.commit()
    db.refresh(raw_doc)

    total_extracted = 0

    if is_pdf:
        # PDF execution path (RAM safe chunking)
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        print(f"PDF detected. Total pages: {total_pages}. Processing in chunks of {chunk_size}...")

        for start_page in range(1, total_pages + 1, chunk_size):
            end_page = min(start_page + chunk_size - 1, total_pages)

            extracted_data = extract_tables_from_batch(converter, file_path, start_page, end_page)

            if not extracted_data:
                continue

            print(f"Extracted {len(extracted_data)} rows from pages {start_page}-{end_page}. Generating embeddings...")

            # Pass start_page to offset the local page numbers inside the chunk
            save_embeddings_to_db(db, raw_doc.id, extracted_data, start_page)
            total_extracted += len(extracted_data)

            gc.collect()

    else:
        # Non-PDF execution path (e.g., Word Docs, Excel) processed directly by docling in one go
        print(f"Non-PDF document detected ({ext}). Processing full document at once...")
        doc_result = converter.convert(file_path)
        extracted_data = extract_tables_from_docling_result(doc_result, base_page_num=1)

        if extracted_data:
            print(f"Extracted {len(extracted_data)} rows. Generating dense and sparse embeddings...")
            save_embeddings_to_db(db, raw_doc.id, extracted_data, 1)
            total_extracted += len(extracted_data)

        gc.collect()

    print(f"Pipeline completed successfully. {total_extracted} total rows saved to DB.")
    db.close()

def save_embeddings_to_db(db, doc_id, extracted_data, start_page):
    """Helper to generate vectors and save to database to avoid code duplication."""
    texts_to_embed = [item["thai_text"] for item in extracted_data]

    embeddings = model.encode(texts_to_embed, return_dense=True, return_sparse=True, return_colbert_vecs=False)
    dense_vecs = embeddings['dense_vecs'].tolist()
    sparse_vecs = embeddings['lexical_weights']

    for i, item in enumerate(extracted_data):
        budget_item = BudgetItem(
            document_id=doc_id,
            # For PDFs, offset the local chunk page number. For Word docs, start_page is 1.
            page_number=(start_page - 1) + item.get("page_number", 1),
            bounding_box=item.get("bounding_box"),
            thai_text=item["thai_text"],
            numerical_data=item.get("numerical_data", [])
        )
        db.add(budget_item)
        db.commit()
        db.refresh(budget_item)

        embedding_entry = SemanticEmbedding(
            budget_item_id=budget_item.id,
            vector=dense_vecs[i],
            sparse_weights=sparse_vecs[i]
        )
        db.add(embedding_entry)

    db.commit()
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

    process_file(args.file_path, budget_year=args.year, department=args.department, doc_type=args.type, chunk_size=args.chunk_size)
