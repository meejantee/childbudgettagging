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
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, page_ranges: str) -> List[Dict[str, Any]]:
    """Extracts tables from a specific page range to conserve RAM."""
    print(f"Converting pages {page_ranges}...")
    doc_result = converter.convert(file_path, page_no=page_ranges)

    extracted_data = []

    # Iterate over native tables found by TableFormer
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

            # Store numerical data separately if needed (for simplicity here, we capture everything in the semantic string,
            # but you can parse out digits into a numerical_data array).

            extracted_data.append({
                "page_number": page_num,
                "thai_text": semantic_string,
                "numerical_data": [], # We rely on semantic_string for now
                "bounding_box": bbox
            })

    return extracted_data

def process_pdf(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 50):
    """
    Main pipeline to extract data using docling page-batching, embed dense/sparse vectors, and save to DB.
    """
    db = SessionLocal()
    converter = setup_docling_converter()

    # Fast initial parse just to get total page count (docling doesn't have a direct quick-count,
    # but for this script we will assume we can estimate or the user knows.
    # To prevent stalling, we will just iterate until docling fails or we hit a max.
    # Alternatively, PyMuPDF can instantly get page counts, but let's just do an arbitrary large loop)
    import pypdfium2 as pdfium
    pdf_doc = pdfium.PdfDocument(file_path)
    total_pages = len(pdf_doc)
    print(f"Total pages detected: {total_pages}. Processing in chunks of {chunk_size}...")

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

    for start_page in range(1, total_pages + 1, chunk_size):
        end_page = min(start_page + chunk_size - 1, total_pages)
        page_ranges = f"{start_page}-{end_page}"

        extracted_data = extract_tables_from_batch(converter, file_path, page_ranges)
        total_extracted += len(extracted_data)

        if not extracted_data:
            continue

        print(f"Extracted {len(extracted_data)} rows from pages {page_ranges}. Generating dense and sparse embeddings...")

        texts_to_embed = [item["thai_text"] for item in extracted_data]

        # Generate Dense and Sparse embeddings simultaneously!
        embeddings = model.encode(texts_to_embed, return_dense=True, return_sparse=True, return_colbert_vecs=False)
        dense_vecs = embeddings['dense_vecs'].tolist()
        sparse_vecs = embeddings['lexical_weights'] # List of dicts {token_id: weight}

        for i, item in enumerate(extracted_data):
            budget_item = BudgetItem(
                document_id=raw_doc.id,
                page_number=item.get("page_number", 1),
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
                sparse_weights=sparse_vecs[i] # Store the lexical weights in JSONB
            )
            db.add(embedding_entry)

        db.commit()

        # Free memory aggressively after each chunk
        del extracted_data, texts_to_embed, embeddings, dense_vecs, sparse_vecs
        gc.collect()

    print(f"Pipeline completed successfully. {total_extracted} total rows saved to DB.")
    db.close()

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Process a large Thai Budget PDF using Docling and save dense/sparse embeddings to pgvector.")
    parser.add_argument("pdf_path", type=str, help="The path to the PDF file to process")
    parser.add_argument("--year", type=int, default=None, help="The budget year (optional)")
    parser.add_argument("--department", type=str, default=None, help="The department name (optional)")
    parser.add_argument("--type", type=str, default=None, help="The document type (optional)")
    parser.add_argument("--chunk_size", type=int, default=50, help="Number of pages to process at once to save RAM")

    args = parser.parse_args()

    process_pdf(args.pdf_path, budget_year=args.year, department=args.department, doc_type=args.type, chunk_size=args.chunk_size)
