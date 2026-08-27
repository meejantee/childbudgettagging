import os
from sqlalchemy import create_engine, Column, Integer, String, Text, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, sessionmaker, relationship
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

    items = relationship("BudgetItem", back_populates="document")

class BudgetItem(Base):
    __tablename__ = "budget_items"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("raw_documents.id"))
    page_number = Column(Integer)
    thai_text = Column(Text, nullable=False)
    numerical_data = Column(JSON, nullable=True) # Stores the extracted budget numbers linked to this text

    document = relationship("RawDocument", back_populates="items")
    embedding = relationship("SemanticEmbedding", back_populates="budget_item", uselist=False)

class SemanticEmbedding(Base):
    __tablename__ = "semantic_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    budget_item_id = Column(Integer, ForeignKey("budget_items.id"))

    # 384 is the default dimension for many sentence-transformers models (e.g. all-MiniLM-L6-v2, paraphrase-multilingual-MiniLM-L12-v2)
    # If we later switch to OpenAI's text-embedding-3-small, it will be 1536.
    # pgvector requires knowing the dimension at table creation time, or we can leave it unconstrained by omitting the size.
    # Leaving it unconstrained allows flexibility if we switch models.
    vector = Column(Vector())

    budget_item = relationship("BudgetItem", back_populates="embedding")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
