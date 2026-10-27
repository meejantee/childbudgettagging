import os
import sys
import psycopg2
from dotenv import load_dotenv
from db_setup import init_db

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

load_dotenv()

def run_migration():
    DB_USER = os.getenv("DB_USER", "unicef_user")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "unicef_password")
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "5432")
    DB_NAME = os.getenv("DB_NAME", "unicef_budget")

    try:
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT
        )
        conn.autocommit = True
        cur = conn.cursor()

        migrations = [
            "ALTER TABLE budget_line_items ALTER COLUMN budget_amount TYPE NUMERIC(20, 2);",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS page_number INTEGER;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS hierarchy_path JSONB;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS hierarchy_breadcrumb TEXT;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS project_name TEXT;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS pf4c_pillar VARCHAR DEFAULT 'Non-Child';",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS secondary_pillar VARCHAR;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS relevance_tier VARCHAR DEFAULT 'Unrelated';",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS child_weight DOUBLE PRECISION DEFAULT 0.0;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS similarity_confidence DOUBLE PRECISION;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS granularity_level VARCHAR DEFAULT 'plan_or_project';",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS is_summary_row BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS is_verified BOOLEAN DEFAULT FALSE;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS raw_amount DOUBLE PRECISION;",
            "ALTER TABLE budget_line_items ADD COLUMN IF NOT EXISTS original_unit VARCHAR DEFAULT 'ล้านบาท';",
            "ALTER TABLE raw_documents ADD COLUMN IF NOT EXISTS raw_tables JSON;"
        ]

        for query in migrations:
            print(f"Executing: {query}")
            cur.execute(query)

        cur.close()
        conn.close()
        init_db()
        print("Migration completed successfully.")

    except Exception as e:
        print(f"Migration failed: {e}")

if __name__ == "__main__":
    run_migration()
