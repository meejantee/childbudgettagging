import os
from sentence_transformers import SentenceTransformer
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding
from extractor import PDFExtractor

# Setup model
# paraphrase-multilingual-MiniLM-L12-v2 is an excellent, fast, small model that supports 50+ languages including Thai.
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
print(f"Loading embedding model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

def process_pdf(file_path, budget_year=None, department=None, doc_type=None):
    """
    Main pipeline to extract data from a PDF, embed the text, and save it all to the database.
    """
    db = SessionLocal()

    print(f"Extracting data from {file_path}...")
    extractor = PDFExtractor()
    extracted_data = extractor.extract_from_file(file_path)

    # 1. Save Raw Document metadata
    raw_doc = RawDocument(
        filename=os.path.basename(file_path),
        budget_year=budget_year,
        department_name=department,
        document_type=doc_type,
        extracted_data=extracted_data
    )
    db.add(raw_doc)
    db.commit()
    db.refresh(raw_doc)

    print(f"Extracted {len(extracted_data)} rows. Generating embeddings...")

    # 2. Process items and generate embeddings
    for item in extracted_data:
        thai_text = item.get("thai_text", "")
        if not thai_text.strip():
            continue

        # Create BudgetItem
        budget_item = BudgetItem(
            document_id=raw_doc.id,
            page_number=item.get("page_number", 1),
            thai_text=thai_text,
            numerical_data=item.get("numerical_data", [])
        )
        db.add(budget_item)
        db.commit() # Commit to get ID
        db.refresh(budget_item)

        # Create SemanticEmbedding
        # In a real production setup with OpenAI, you'd make an API call here.
        # Since we use sentence-transformers, we embed locally.
        vector = model.encode(thai_text).tolist()

        embedding_entry = SemanticEmbedding(
            budget_item_id=budget_item.id,
            vector=vector
        )
        db.add(embedding_entry)

    db.commit()
    print("Pipeline completed successfully. Data saved to DB.")
    db.close()

if __name__ == "__main__":
    # Example usage (you would provide an actual PDF path here)
    # process_pdf("example_budget.pdf", budget_year=2024, department="Education", doc_type="Draft")
    print("Pipeline module ready.")
