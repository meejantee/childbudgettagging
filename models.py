import os
from sqlalchemy import create_engine, Column, Integer, BigInteger, Float, String, Text, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
from sqlalchemy.dialects.postgresql import JSONB
from pgvector.sqlalchemy import Vector
from dotenv import load_dotenv

load_dotenv()

DB_USER = os.getenv("DB_USER", "unicef_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "unicef_password")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "unicef_budget")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

class RawDocument(Base):
    __tablename__ = "raw_documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    budget_year = Column(Integer, nullable=True)
    department_name = Column(String, nullable=True)
    document_type = Column(String, nullable=True)
    extracted_data = Column(JSON, nullable=True) # Full JSON dump of the extracted structure for reference
    raw_tables = Column(JSON, nullable=True) # Stores the raw Pandas DataFrames from Docling for debugging UI

    items = relationship("BudgetItem", back_populates="document")
    pending_items = relationship("PendingReview", back_populates="document")
    structured_items = relationship("BudgetLineItem", back_populates="document")

class PendingReview(Base):
    __tablename__ = "pending_reviews"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer)
    raw_text = Column(Text, nullable=False)
    extracted_numbers = Column(JSON, nullable=True)
    reason = Column(String, nullable=False) # e.g., "Regex failed", "Low confidence"

    document = relationship("RawDocument", back_populates="pending_items")

class BudgetLineItem(Base):
    __tablename__ = "budget_line_items"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer, nullable=True)
    fiscal_year = Column(Integer, index=True)
    ministry = Column(String, index=True)

    # Thailand Budget Specific Hierarchies
    national_strategy = Column(String, index=True, nullable=True) # ยุทธศาสตร์ชาติ
    master_plan = Column(String, index=True, nullable=True) # แผนแม่บท
    strategic_plan = Column(String, index=True, nullable=True) # ยุทธศาสตร์การจัดสรร
    project_plan = Column(String, index=True, nullable=True) # แผนงาน/โครงการ

    budget_amount = Column(Float, nullable=False) # Changed to Float to support infinitely large government currency values safely across all OS
    enriched_context = Column(Text, nullable=True) # The sentence we generate for the AI to embed

    document = relationship("RawDocument", back_populates="structured_items")
    embedding = relationship("SemanticEmbedding", back_populates="budget_line_item", uselist=False)

class BudgetItem(Base):
    """DEPRECATED: Old raw text chunks. Keeping for schema compatibility during migration."""
    __tablename__ = "budget_items"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer)
    bounding_box = Column(JSON, nullable=True)
    thai_text = Column(Text, nullable=False)
    numerical_data = Column(JSON, nullable=True)

    document = relationship("RawDocument", back_populates="items")
    # Removed relationship to SemanticEmbedding

class SemanticEmbedding(Base):
    __tablename__ = "semantic_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    # Linked to the structured table now
    budget_line_item_id = Column(Integer, ForeignKey("budget_line_items.id"))

    # Dimensions:
    # BAAI/bge-m3 outputs 1024-dimensional vectors.
    # OpenAI text-embedding-3-small outputs 1536.
    # Leaving Vector() unconstrained allows us to switch models easily without migrating the schema.
    vector = Column(Vector())
    sparse_weights = Column(JSONB, nullable=True) # For hybrid lexical search

    budget_line_item = relationship("BudgetLineItem", back_populates="embedding")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
