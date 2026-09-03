from sqlalchemy import text
from models import engine

def run_migration():
    print("Connecting to the database to alter the schema...")
    try:
        with engine.begin() as conn:
            # Safely alter the column type to BIGINT
            conn.execute(text("ALTER TABLE budget_line_items ALTER COLUMN budget_amount TYPE BIGINT;"))
        print("✅ Successfully updated 'budget_amount' to BIGINT in the database!")
    except Exception as e:
        print(f"❌ Error during migration: {e}")

if __name__ == "__main__":
    run_migration()
