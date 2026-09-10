from sqlalchemy import text
from models import engine

def run_migration():
    print("Connecting to the database to alter the schema...")
    try:
        with engine.begin() as conn:
            # 1. Safely alter the budget amount column type to DOUBLE PRECISION (Float)
            conn.execute(text("ALTER TABLE budget_line_items ALTER COLUMN budget_amount TYPE DOUBLE PRECISION;"))
            print("✅ Successfully updated 'budget_amount' to FLOAT in the database!")

            # 2. Add the new raw_tables JSON column to raw_documents for the UI debugging view
            try:
                conn.execute(text("ALTER TABLE raw_documents ADD COLUMN raw_tables JSON;"))
                print("✅ Successfully added 'raw_tables' column to the database!")
            except Exception as e:
                # Catch error if column already exists
                if "already exists" in str(e):
                    print("✅ Column 'raw_tables' already exists.")
                else:
                    raise e
    except Exception as e:
        print(f"❌ Error during migration: {e}")

if __name__ == "__main__":
    run_migration()
