import os
from sqlalchemy import create_engine, Column, Integer, BigInteger, Float, String, Text, ForeignKey, JSON, Numeric, Boolean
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

class PF4CCategory(Base):
    __tablename__ = "pf4c_categories"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, unique=True, index=True, nullable=False)
    relevance_tier = Column(String, nullable=False, default="Direct") # 'Direct' or 'Indirect'
    default_weight = Column(Float, nullable=False, default=1.0) # 0.0 to 1.0 (e.g. 1.0 = 100%, 0.3 = 30%)
    keywords = Column(Text, nullable=False, default="")
    is_active = Column(Boolean, default=True)

class BudgetLineItem(Base):
    __tablename__ = "budget_line_items"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer, nullable=True)
    fiscal_year = Column(Integer, index=True)
    ministry = Column(String, index=True)
    strategic_plan = Column(String, index=True, nullable=True)
    hierarchy_path = Column(JSONB, nullable=True)
    hierarchy_breadcrumb = Column(Text, nullable=True)
    project_name = Column(Text, nullable=True)
    pf4c_pillar = Column(String, default='Non-Child')
    secondary_pillar = Column(String, nullable=True)
    relevance_tier = Column(String, default='Unrelated')
    child_weight = Column(Float, default=0.0)
    similarity_confidence = Column(Float, nullable=True)
    granularity_level = Column(String, default='plan_or_project')
    is_summary_row = Column(Boolean, default=False)
    is_verified = Column(Boolean, default=False)
    raw_amount = Column(Float, nullable=True)
    original_unit = Column(String, default='ล้านบาท')
    budget_amount = Column(Float, nullable=False)
    enriched_context = Column(Text, nullable=True)

    document = relationship("RawDocument", back_populates="structured_items")
    embedding = relationship("SemanticEmbedding", back_populates="budget_line_item", uselist=False)

class BudgetItem(Base):
    __tablename__ = "budget_items"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer)
    bounding_box = Column(JSON, nullable=True) # Metadata for UI mapping
    thai_text = Column(Text, nullable=False)
    numerical_data = Column(JSON, nullable=True) # Stores the extracted budget numbers linked to this text

    document = relationship("RawDocument", back_populates="items")

class SemanticEmbedding(Base):
    __tablename__ = "semantic_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    budget_line_item_id = Column(Integer, ForeignKey("budget_line_items.id"), nullable=True)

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
