# UNICEF Thailand — Child Budget Tagging & PF4C System (`AGENTS.md`)

> Project knowledge, setup instructions, database schema, and UNICEF Public Finance for Children (PF4C) tagging conventions for coding agents working in this repository across any workstation.

---

## 1. Project Overview & Tech Stack

This application extracts line items from Thai national budget PDFs (such as Budget Bureau *เล่มที่ 3*, e.g., FY 2569 / BE 2569) and classifies them into **UNICEF PF4C Pillars**, **Relevance Tiers** (`Direct`, `Indirect`, `Unrelated`), and **Child Attribution Weights** (`100%`, `20%–30%`, `0%`).

* **UI Framework:** Streamlit (`app.py`) + Plotly Express interactive charts + custom CSS & client-side JS timer.
* **Database:** PostgreSQL 16 with `pgvector` extension (`docker-compose.yml`), SQLAlchemy ORM (`models.py`), and `psycopg2`.
* **PDF Extraction Engines (`EXTRACTION_ENGINE` / `PARSER_BACKEND`):**
  * **Cloud API (Current Default):** `llamaparse` (LlamaCloud API vision/markdown table parser).
  * **Local Offline Fallback / On-Prem GPU:** `docling` (`TableFormerMode.ACCURATE` or `fast`).
* **Semantic Embeddings & AI Tagging:**
  * **Cloud API (Current Default):** OpenRouter / OpenAI-compatible embeddings (`nvidia/nemotron-3-embed-1b:free` or `text-embedding-3-small`) + Chat LLM (`google/gemma-4-31b-it:free` or `gpt-4o-mini` for `search.py` explanations).
  * **Local Offline Fallback / On-Prem GPU:** `BAAI/bge-m3` via `FlagEmbedding` + PyTorch (supports FP16 on CUDA) and local Ollama (`http://localhost:11434/v1`).

---

## 2. Fresh Laptop Setup & Identical Database Creation

### Prerequisites
* Docker Desktop (or PostgreSQL 16 + `pgvector` extension)
* Python 3.11+ (tested on Python 3.13)
* Git

### Step-by-Step Setup (Windows PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/meejantee/childbudgettagging.git
cd childbudgettagging

# 2. Create virtual environment and install dependencies
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Configure environment variables (NEVER commit .env to Git)
Copy-Item .env.example .env
# Edit .env to fill in LLAMA_CLOUD_API_KEY, OPENAI_API_KEY, CHAT_API_KEY (or copy .env securely from previous laptop)

# 4. Start PostgreSQL 16 + pgvector container
docker compose up -d

# 5. Create database extension, all 6 tables, seed default PF4C categories, and apply schema migrations
python db_setup.py
python migrate.py

# 6. Launch the Streamlit UI
.\venv\Scripts\streamlit.exe run app.py
```

> **Note:** On first boot of `app.py`, `init_db()` (imported from `db_setup.py`) is safe and idempotent — running `python db_setup.py` followed by `python migrate.py` guarantees the exact PostgreSQL schema (`NUMERIC(20, 2)` for `budget_amount` and all extended columns like `raw_tables` on `raw_documents`).

---

## 3. Database Schema & Developer Pitfalls (`models.py`)

### Tables
| Table Name | SQLAlchemy Model | Purpose |
|---|---|---|
| `raw_documents` | `RawDocument` | Uploaded filename, `budget_year`, `department_name`, `extracted_data`, `raw_tables` (JSON). |
| `budget_line_items` | `BudgetLineItem` | Parsed line items: `fiscal_year`, `ministry`, `strategic_plan` (clean Department / Agency name), `hierarchy_path` (`JSONB`), `project_name`, `pf4c_pillar`, `secondary_pillar`, `relevance_tier`, `child_weight`, `granularity_level`, `is_summary_row`, `is_verified`, `raw_amount`, `original_unit`, `budget_amount`, `enriched_context`. |
| `budget_items` | `BudgetItem` | Raw extracted Thai text (`thai_text`), `page_number`, `bounding_box`, and `numerical_data`. |
| `semantic_embeddings` | `SemanticEmbedding` | `budget_line_item_id` FK (`budget_line_items.id`), `vector` (`Vector()` unconstrained dimensions — works seamlessly with `1024`-dim `bge-m3`, `1536`-dim OpenAI, etc.), `sparse_weights` (`JSONB`). |
| `pending_reviews` | `PendingReview` | Borderline items (`0.42 <= best_sim < 0.52`) or failed validation rows for human review. |
| `pf4c_categories` | `PF4CCategory` | Dynamic 6 default PF4C pillars seeded by `db_setup.py` (`name`, `relevance_tier`, `default_weight`, `keywords`, `is_active`). |

### Critical Developer Rules
1. **Foreign Key Constraint on Deletes:** `semantic_embeddings.budget_line_item_id` references `budget_line_items.id`. Always delete matching rows from `SemanticEmbedding` **before** deleting a `BudgetLineItem`.
2. **Windows Console Encoding:** Windows PowerShell defaults to `cp1252`, which throws `UnicodeEncodeError` when printing Thai text (`฿`, Thai script). Always prefix Python scripts that print Thai characters with:
   ```powershell
   $env:PYTHONIOENCODING="utf-8"
   ```
3. **Preserve Explicit Weights:** `get_budget_data()` in `app.py` only falls back to `PF4CCategory` default tier/weight when `item.child_weight` is `None`; it respects item-level overrides (such as capital items set to `Indirect / 0.20`).
4. **Never Commit Secrets or Cached PDFs:** `.env` is in `.gitignore`. Keep API keys strictly inside local `.env` and share updated configuration templates via `.env.example`.

---

## 4. Core Repository Architecture

* **`app.py`** — Multi-tab Streamlit dashboard (`PF4C Executive Dashboard`, `Document Upload & Ingestion Wizard`, `Verification & Pending Queue`, `Weight Manager`, `Raw Tables`, `AI Settings`).
* **`pipeline.py`** — Extraction (`extract_with_llamaparse` / `extract_tables_from_batch` / `extract_chunks_from_docling_result`), page filtering (`should_process_pdf_page`), Thai PDF normalization (`clean_thai_pdf_text`), Parent-Anchor reconciliation (`extract_page_project_anchors`, `update_anchor_state_and_enrich`, `reconcile_department_items_with_ceiling`), and PF4C semantic/rule routing (`validate_and_route_item`).
* **`toc_scanner.py`** — Scans `สารบัญ` (Table of Contents) to map Book page numbers to physical PDF page numbers, cleans font-corrupted Thai agency names (`_clean_toc_entity_name`), and extracts official Budget Bureau ceilings (`official_ceiling_m`) per Ministry & Department.
* **`models.py` / `db_setup.py` / `migrate.py`** — PostgreSQL schema, `pgvector` initialization, PF4C category seeding, and additive migrations.
* **`search.py`** — Bilingual semantic + lexical hybrid search over `SemanticEmbedding` and Chat LLM match explanations (`explain_match`).
* **`manifest.py`** — Chunk checkpoint persistence in `uploads_cache/checkpoints.json` for safe halt/resume of large PDFs.

---

## 5. PF4C Tagging Methodology & Extraction Rules

### A. Parent-Anchor Local Ceiling Method (`pipeline.py`)
* **Anchor Extraction:** `extract_page_project_anchors()` parses parent `โครงการ` (Projects) and `ผลผลิต` (Outputs) along with FY ceiling totals while ignoring Section 7 MTEF multi-year lifetime totals (`วงเงินทั้งสิ้นของโครงการ`).
* **Full-Title & Context Inheritance:** `update_anchor_state_and_enrich()` expands truncated summary titles (e.g., `โครงการที่ 1 : โครงการส่งเสริม...`) using matching anchors disambiguated by item number and amount, and appends `| โครงการหลัก: <Title> (วงเงินโครงการ: <Ceiling> บาท)` to leaf sub-items.
* **Anti-Double-Counting Reconciliation (`reconcile_department_items_with_ceiling`):**
  * Filters macro overview rollups (`งบประมาณรายจ่าย`, `รวมทั้งสิ้น`, `หน่วยงานในกำกับ`), pure outline headings, MTEF multi-year commitment sub-rows (`วงเงินทั้งสิ้น`, `ปี 25xx ตั้งงบประมาณ/ผูกพันงบประมาณ`), and 4-level capital category rollups (`^\d+\.\d+\.\d+\.\d+\s+(?:ครุภัณฑ์|ค่าก่อสร้าง|ค่าที่ดิน)`) when `(1)`, `(2)` sub-items exist on the same page.
  * Nets parent `โครงการ` / `ผลผลิต` headers against linked leaf sub-items so child expenditure rows never double-count or exceed their parent project ceiling or department ceiling.

### B. Activity-Based PF4C Classification Rules
1. **Bottom-Up Leaf Evaluation:** Every line item is classified on its own text + parent project context, regardless of whether the parent agency has a non-child mandate (e.g., a playground item under CODI / พอช. or MoI is tagged Direct).
2. **Direct Child Programmes (100%):** Frontline child transfers and youth programs (e.g., `เงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด`, `สงเคราะห์เด็กในครอบครัว`, `สภาเด็กและเยาวชน`, youth immunization, daycare subsidies, child protection campaigns).
3. **Indirect (20%–30%):**
   * Social welfare & community support (`สวัสดิการชุมชน`, low-income housing, vulnerable family grants `กลุ่มเปราะบาง`, family development centers, disability welfare/rehab grants).
   * **Capital Outlays & Durables Rule:** Construction, vehicles, and IT/office equipment (`ก่อสร้างอาคาร`, `ครุภัณฑ์`, `รถโดยสาร`, `ยานพาหนะ`, `อุปกรณ์เครือข่าย`) serving child shelters (`บ้านพักเด็ก`, `สถานสงเคราะห์เด็ก`) are downgraded from Direct 100% to **Indirect (20%)** rather than treated as 100% direct child cash transfers.
4. **Exclusions (Unrelated 0%):**
   * **Non-Child Demographics:** Elderly programs (`ผู้สูงอายุ`, `คนชรา`) without explicit child keywords are forced to `Non-Child / Unrelated`.
   * **Routine Overheads:** Agency utilities, overtime meals, meeting allowances, office supplies, and general digital/HR/anti-corruption admin ops.

### C. Thai PDF Orthography & Parsing Guardrails
* `clean_thai_pdf_text()` (`pipeline.py`) and `fix_thai_spelling_glitches()` (`app.py`) fix separated **Sara Am (`ำ`)** (`ด า` → `ดำ`, `อ า` → `อำ`, `ต ่า` → `ต่ำ`), separated **Mai Taikhu** (`เป ็ น` → `เป็น`), and `ป้ าหมาย` → `เป้าหมาย`.
* Quantity/unit cells (`^\d+\s*(?:แห่ง|คัน|ชุด|โครงการ|คน|...)$`) are excluded from `text_cells` in `validate_and_route_item()` so `1 แห่ง` / `1 คัน` never overwrite project titles.

---

## 6. UI Conventions (`app.py`)

* **Color Palette (`UNICEF_COLORS`):**
  * `Direct`: `#00AEEF` (UNICEF Primary Blue)
  * `Indirect`: `#98DFF9` (Light Cyan — child-related secondary)
  * `Unrelated`: `#FF7100` (Vibrant Orange — non-child)
  * Stacked Department bar charts use explicit ordering: `Direct` → `Indirect` → `Unrelated`.
* **Interactive Cross-Filtering:** `st.plotly_chart(..., on_select="rerun", selection_mode="points")` on the 7-Department bar chart and PF4C Donut chart filters the table below, paired with an active filter banner and `✖️ Clear Filter` button (using an incrementing widget key version counter).
* **Table Tier Styling:** `apply_table_tier_styling()` applies subtle pastel row tints, colored pill badges on `Relevance Tier`, and formatted weights on `Child Weight (%)`.
* **Performance & Sync Fixes:** Uses client-side JavaScript interval for the live upload timer (avoiding 1s Python DOM reruns) and synchronous Streamlit `on_change` callbacks (`_on_min_toggle`, `_on_sub_toggle`) for TOC parent-child checkboxes.
