import os
import gc
import datetime
import functools
from typing import List, Dict, Any
import re
import pandas as pd
import numpy as np
from decimal import Decimal
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.chunking import HybridChunker
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import SentenceTransformer
from pythainlp.util import normalize as thai_normalize
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding, PendingReview, BudgetLineItem
from io import StringIO
import tempfile
from pypdf import PdfReader, PdfWriter
import uuid

@functools.lru_cache(maxsize=1)
def get_model(model_name: str = None):
    """Dynamically loads the model based on current os.environ settings."""
    MODEL_NAME = model_name or os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    IS_BGE = "bge-m3" in MODEL_NAME.lower()
    IS_OPENAI_COMPATIBLE = "text-embedding" in MODEL_NAME.lower() or os.getenv("OPENAI_BASE_URL") is not None

    model = None
    openai_client = None

    if IS_OPENAI_COMPATIBLE:
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        if not api_key and base_url:
            api_key = "dummy-key-for-local"

        if not api_key:
            print("WARNING: OPENAI_API_KEY is not set. You will not be able to generate embeddings.")
        else:
            client_kwargs = {"api_key": api_key}
            if base_url:
                client_kwargs["base_url"] = base_url
            openai_client = OpenAI(**client_kwargs)
    elif IS_BGE:
        model = BGEM3FlagModel(MODEL_NAME, use_fp16=True)
    else:
        model = SentenceTransformer(MODEL_NAME, trust_remote_code=True)

    return model, IS_BGE, IS_OPENAI_COMPATIBLE, openai_client, MODEL_NAME

def setup_docling_converter() -> DocumentConverter:
    """Configures Docling to explicitly use TableFormer for strict grid parsing."""
    pipeline_options = PdfPipelineOptions(do_table_structure=True)

    docling_mode_str = os.getenv("DOCLING_MODE", "accurate").lower()
    if docling_mode_str == "fast":
        pipeline_options.table_structure_options.mode = TableFormerMode.FAST
    else:
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.DOCX],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )

def normalize_fiscal_year(year: int = None) -> int:
    if year and year > 0:
        return year + 543 if year < 2400 else year
    return None

def detect_fiscal_year_from_text(text: str, filename: str = "") -> int:
    thai_to_arabic = str.maketrans('๐๑๒๓๔๕๖๗๘๙', '0123456789')
    text = text.translate(thai_to_arabic)
    filename = filename.translate(thai_to_arabic)
    combined_text = filename + " " + text
    explicit_match = re.search(r'(?:ปีงบประมาณ|พ\.ศ\.|ปี|FY|Fiscal\s*Year)\s*(?:พ\.ศ\.)?\s*(25[5-9]\d|20[1-4]\d)', combined_text)
    if explicit_match:
        return normalize_fiscal_year(int(explicit_match.group(1)))
    standalone_match = re.search(r'\b(25[6-8]\d)\b', combined_text)
    if standalone_match:
        return normalize_fiscal_year(int(standalone_match.group(1)))
    return datetime.date.today().year + 543

def condition_budget_dataframe(df: pd.DataFrame, last_hierarchy_values: dict) -> tuple[pd.DataFrame, dict]:
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(r'<br/?>|<br>', '\n', regex=True)
            df[col] = df[col].apply(lambda x: thai_normalize(x) if isinstance(x, str) else x)

    def smart_split_cell(val):
        if not isinstance(val, str): return val
        if '\n' in val:
            lines = [line.strip() for line in val.split('\n') if line.strip()]
            if len(lines) > 1: return lines
        if '-' in val:
            if re.match(r'^-?\d+(?:,\d+)*(?:\.\d+)?$', val.replace(" ", "")): return val
            words = [w.strip() for w in re.split(r'(?:^|\s)-\s+', val) if w.strip()]
            if len(words) > 1:
                if val.strip().startswith('-') and re.match(r'^\d', words[0]): words[0] = '-' + words[0]
                return words
            words = [w.strip() for w in val.split('-') if w.strip()]
            if len(words) > 1 and len(words[0]) > 3: return [words[0], words[1]]
        num_dash_spaced = r'^([\d\.\-]+\s+)+[\d\.\-]+$'
        if re.match(num_dash_spaced, val): return [v for v in val.split(' ') if v]
        return val

    for col in df.columns:
        df[col] = df[col].apply(smart_split_cell)

    def pad_row_lists(row):
        max_len = 1
        for val in row:
            if isinstance(val, list): max_len = max(max_len, len(val))
        padded_row = []
        for val in row:
            if isinstance(val, list): padded_row.append(val + [np.nan] * (max_len - len(val)))
            else: padded_row.append([val] * max_len)
        return pd.Series(padded_row, index=row.index)

    df = df.apply(pad_row_lists, axis=1)
    df = df.explode(list(df.columns)).reset_index(drop=True)
    df = df.replace({np.nan: "", "None": ""})

    text_cols = []
    for col in df.columns:
        col_series = df[col].replace("", np.nan).dropna()
        if len(col_series) > 0:
            numeric_ratio = col_series.astype(str).str.match(r'^-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$').mean()
            if numeric_ratio <= 0.5:
                text_cols.append(col)

    if last_hierarchy_values.get("num_cols") == len(df.columns):
        for i, col in enumerate(df.columns):
            if col in text_cols and (df.at[0, col] == "" or pd.isna(df.at[0, col])):
                df.at[0, col] = last_hierarchy_values["cols"].get(i, "")

    for col in text_cols:
        df[col] = df[col].replace("", np.nan).ffill().fillna("")

    last_hierarchy_values["num_cols"] = len(df.columns)
    last_hierarchy_values["cols"] = {}
    for i, col in enumerate(df.columns):
        if col in text_cols and not df.empty:
            last_hierarchy_values["cols"][i] = df[col].iloc[-1]

    return df, last_hierarchy_values

def extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=1, model_name="BAAI/bge-m3", is_openai=False) -> List[Dict[str, Any]]:
    extracted_data = []
    tokenizer_name = model_name if not is_openai else "sentence-transformers/all-MiniLM-L6-v2"
    chunker = HybridChunker(tokenizer=tokenizer_name)
    seen_table_refs = set()

    page_contexts = {}
    for text_item in doc_result.document.texts:
        if "หน่วย" in text_item.text or "ล้านบาท" in text_item.text:
            prov = next(iter(text_item.prov)) if text_item.prov else None
            if prov:
                page_contexts[prov.page_no] = text_item.text.strip()

    chunk_iter = chunker.chunk(doc_result.document)

    for chunk in chunk_iter:
        bbox = None
        page_num = 1
        is_table = False
        table_ref = None

        if chunk.meta.doc_items and len(chunk.meta.doc_items) > 0:
            first_item = chunk.meta.doc_items[0]
            if hasattr(first_item, 'prov') and first_item.prov:
                prov = next(iter(first_item.prov))
                page_num = prov.page_no
                if hasattr(prov, 'bbox') and prov.bbox:
                    bbox = prov.bbox.model_dump()

            for item in chunk.meta.doc_items:
                if item.label == "table":
                    is_table = True
                    if hasattr(item, 'get_ref'):
                        table_ref = item.get_ref().cref
                    break

        has_million_modifier = False
        if is_table and table_ref in raw_tables_map:
            if table_ref in seen_table_refs:
                continue
            seen_table_refs.add(table_ref)

            table_metadata = raw_tables_map[table_ref]
            df = table_metadata["df"]
            has_million_modifier = table_metadata.get("has_million_modifier", False)

            for index, row in df.iterrows():
                row_items = []
                for col in df.columns:
                    val = str(row[col]).strip()
                    if val and val != "None":
                        row_items.append(f"{col}: {val}")

                if not row_items:
                    continue

                semantic_string = " | ".join(row_items)
                semantic_string = thai_normalize(semantic_string)

                if page_num in page_contexts:
                    semantic_string += f" | บริบทหน้า: {page_contexts[page_num]}"

                found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

                row_data = row.to_dict()
                extracted_data.append({
                    "page_number": base_page_num + (page_num - 1),
                    "thai_text": semantic_string,
                    "numerical_data": found_numbers,
                    "bounding_box": bbox,
                    "is_table": is_table,
                    "has_million_modifier": has_million_modifier,
                    "row_data": row_data
                })
        else:
            contextualized_text = chunker.serialize(chunk=chunk)
            semantic_string = thai_normalize(contextualized_text)

            if page_num in page_contexts:
                semantic_string += f"\n| บริบทหน้า: {page_contexts[page_num]}"

            if not semantic_string or not semantic_string.strip():
                continue

            found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

            extracted_data.append({
                "page_number": base_page_num + (page_num - 1),
                "thai_text": semantic_string,
                "numerical_data": found_numbers,
                "bounding_box": bbox,
                "is_table": is_table,
                "has_million_modifier": has_million_modifier,
                "row_data": None
            })

    return extracted_data

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, start_page: int, end_page: int, model_name: str, is_openai: bool) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import tempfile
    from pypdf import PdfReader, PdfWriter
    import uuid
    import os

    print(f"Converting pages {start_page}-{end_page}...")
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, f"chunk_{uuid.uuid4().hex}.pdf")

    extracted_data = []
    raw_tables_data = []
    try:
        reader = PdfReader(file_path)
        writer = PdfWriter()

        for i in range(start_page - 1, end_page):
            writer.add_page(reader.pages[i])

        with open(temp_path, "wb") as temp_pdf:
            writer.write(temp_pdf)

        doc_result = converter.convert(temp_path)

        if not hasattr(converter, "last_hierarchy_values"):
            converter.last_hierarchy_values = {"num_cols": 0, "cols": {}}

        raw_tables_map = {}
        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            has_million_modifier = False

            df = table.export_to_dataframe()
            df, converter.last_hierarchy_values = condition_budget_dataframe(df, converter.last_hierarchy_values)

            raw_tables_data.append({
                "page": start_page + (page_num - 1),
                "table_json": df.to_json(orient="records"),
                "table_html": table.export_to_html()
            })

            if hasattr(table, 'get_ref'):
                df_dedup = df.drop_duplicates()
                raw_tables_map[table.get_ref().cref] = {
                    "df": df_dedup,
                    "has_million_modifier": has_million_modifier
                }

        extracted_data = extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=start_page, model_name=model_name, is_openai=is_openai)

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"Warning: Could not remove temporary chunk file {temp_path}: {e}")

    return extracted_data, raw_tables_data

def extract_with_llamaparse(file_path: str, start_page: int, end_page: int) -> List[Dict[str, Any]]:
    import os
    import re
    from llama_parse import LlamaParse
    import pandas as pd
    from io import StringIO
    from pythainlp.util import normalize as thai_normalize
    import tempfile
    from pypdf import PdfReader, PdfWriter
    import uuid

    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError("LLAMA_CLOUD_API_KEY is not set but LlamaParse is selected as the extraction engine.")

    print(f"Slicing pages {start_page}-{end_page} for LlamaParse...")
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, f"llamaparse_{uuid.uuid4().hex}.pdf")

    extracted_data = []
    try:
        reader = PdfReader(file_path)
        writer = PdfWriter()
        for i in range(start_page - 1, min(end_page, len(reader.pages))):
            writer.add_page(reader.pages[i])
        with open(temp_path, "wb") as temp_pdf:
            writer.write(temp_pdf)

        print("Uploading file slice to LlamaParse...")

        THAI_BUDGET_PARSE_PROMPT = (
            "This is a Thai government budget document containing borderless multi-column financial tables. "
            "1. Always reconstruct aligned text and numbers into strict Markdown pipe tables. "
            "2. Never unroll columns vertically; keep each line item horizontally aligned with its numeric budget allocation. "
            "3. If a single cell contains multiple stacked sub-items or numbers, separate them with <br> so row alignment is preserved. "
            "4. Always preserve page-level unit headers such as 'หน่วย: ล้านบาท' (Unit: Millions of Baht)."
        )

        parser = LlamaParse(
            api_key=api_key,
            result_type="markdown",
            language="th",
            do_not_unroll_columns=True,
            split_by_page=True,
            system_prompt_append=THAI_BUDGET_PARSE_PROMPT,
        )

        documents = parser.load_data(temp_path)

        if not documents:
            return []

        last_hierarchy_values = {"num_cols": 0, "cols": {}}

        for doc_idx, doc in enumerate(documents):
            text = doc.text
            page_num = start_page + doc_idx

            table_pattern = r'(\\|.*?\\|\\n\\|[-| :]+\\|\\n(?:\\|.*?\\|\\n)+)'
            tables = re.findall(table_pattern, text)

            has_million_modifier = False
            if "ล้านบาท" in text or "หน่วย:ล้าน" in text or "หน่วยล้าน" in text:
                has_million_modifier = True

            for table_md in tables:
                try:
                    df = pd.read_csv(StringIO(table_md), sep='|').dropna(how='all', axis=1).dropna(how='all', axis=0)
                    df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]

                    df, last_hierarchy_values = condition_budget_dataframe(df, last_hierarchy_values)

                    for index, row in df.iterrows():
                        row_items = []
                        for col in df.columns:
                            if "Unnamed" in str(col): continue
                            val = str(row[col]).strip()
                            if val and val != "None" and val != "nan" and not set(val).issubset({'-', ' '}):
                                row_items.append(f"{col}: {val}")

                        if not row_items: continue

                        semantic_string = " | ".join(row_items)
                        semantic_string = thai_normalize(semantic_string)
                        found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

                        extracted_data.append({
                            "page_number": page_num,
                            "thai_text": semantic_string,
                            "numerical_data": found_numbers,
                            "bounding_box": None,
                            "is_table": True,
                            "has_million_modifier": has_million_modifier,
                            "row_data": row.to_dict()
                        })
                except Exception as e:
                    print(f"Failed to parse a LlamaParse table: {e}")

        return extracted_data
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def process_file(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 50, stop_event=None):
    model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME = get_model()

    db = SessionLocal()
    extraction_engine = os.getenv("PARSER_BACKEND", "docling").lower()
    converter = None
    if extraction_engine == "docling":
        converter = setup_docling_converter()

    filename = os.path.basename(file_path)
    _, ext = os.path.splitext(filename.lower())
    is_pdf = ext == '.pdf'

    if budget_year is None or budget_year == 0:
        budget_year = detect_fiscal_year_from_text("", filename)

    existing_doc = db.query(RawDocument).filter(RawDocument.filename == filename).first()
    resume_start_page = 1

    if existing_doc and is_pdf:
        raw_doc = existing_doc
        print(f"Found existing document: {filename}. Checking progress...")
        from sqlalchemy import func
        max_page = db.query(func.max(BudgetItem.page_number)).filter(BudgetItem.document_id == raw_doc.id).scalar()

        if max_page:
            from pypdf import PdfReader
            total_pages_check = len(PdfReader(file_path).pages)

            if max_page >= total_pages_check:
                resume_start_page = max_page + 1
            else:
                completed_chunks = max_page // chunk_size
                resume_start_page = (completed_chunks * chunk_size) + 1
        all_raw_tables = raw_doc.raw_tables or []
    else:
        raw_doc = RawDocument(
            filename=filename,
            budget_year=budget_year,
            department_name=department,
            document_type=doc_type,
            extracted_data={},
            raw_tables=[]
        )
        db.add(raw_doc)
        db.commit()
        db.refresh(raw_doc)
        all_raw_tables = []

    total_extracted = 0

    if is_pdf:
        from pypdf import PdfReader
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)

        if resume_start_page > total_pages:
            db.close()
            return

        for start_page in range(resume_start_page, total_pages + 1, chunk_size):
            if stop_event and stop_event.is_set():
                break

            end_page = min(start_page + chunk_size - 1, total_pages)

            if extraction_engine == "llamaparse":
                extracted_data = extract_with_llamaparse(file_path, start_page, end_page)
                raw_tables = []
            else:
                extracted_data, raw_tables = extract_tables_from_batch(converter, file_path, start_page, end_page, MODEL_NAME, IS_OPENAI)

            all_raw_tables.extend(raw_tables)

            if not extracted_data:
                continue

            save_embeddings_to_db(db, raw_doc.id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
            total_extracted += len(extracted_data)

            import gc
            gc.collect()

    else:
        if extraction_engine == "llamaparse":
             # LlamaParse handles word docs natively without paging easily
             extracted_data = extract_with_llamaparse(file_path, 1, 1) # Note: page bounds aren't used exactly for docx in our slice fallback, but llama handles it.
             if extracted_data:
                 save_embeddings_to_db(db, raw_doc.id, extracted_data, 1, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
                 total_extracted += len(extracted_data)
        else:
            doc_result = converter.convert(file_path)
            raw_tables_map = {}
            last_hierarchy_values = {"num_cols": 0, "cols": {}}
            for table in doc_result.document.tables:
                page_num = next(iter(table.prov)).page_no if table.prov else 1
                has_million_modifier = False

                df = table.export_to_dataframe()
                df, last_hierarchy_values = condition_budget_dataframe(df, last_hierarchy_values)

                all_raw_tables.append({
                    "page": page_num,
                    "table_json": df.to_json(orient="records"),
                    "table_html": table.export_to_html()
                })

                if hasattr(table, 'get_ref'):
                    df_dedup = df.drop_duplicates()
                    raw_tables_map[table.get_ref().cref] = {
                        "df": df_dedup,
                        "has_million_modifier": has_million_modifier
                    }

            extracted_data = extract_chunks_from_docling_result(doc_result, raw_tables_map, base_page_num=1, model_name=MODEL_NAME, is_openai=IS_OPENAI)

            if extracted_data:
                save_embeddings_to_db(db, raw_doc.id, extracted_data, 1, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
                total_extracted += len(extracted_data)

        import gc
        gc.collect()

    raw_doc.raw_tables = all_raw_tables
    db.commit()
    db.close()

PF4C_PILLARS = {
    "Early Childhood Development": ("Direct", "พัฒนาการเด็กปฐมวัย เงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด ศูนย์พัฒนาเด็กเล็ก นมโรงเรียน โภชนาการเด็ก early childhood care grant"),
    "Education": ("Direct", "การศึกษาขั้นพื้นฐาน โรงเรียน นักเรียน ทุนการศึกษา การเรียนรู้ เด็กพิการเรียนร่วม basic education school students"),
    "Maternal & Child Health": ("Direct", "อนามัยแม่และเด็ก สุขภาพเด็ก วัคซีนเด็ก ทารกแรกเกิด โรคในเด็ก กุมารเวชกรรม maternal and child health immunization"),
    "Child Protection": ("Direct", "การคุ้มครองเด็ก สวัสดิภาพเด็กและเยาวชน การค้ามนุษย์ เด็กกำพร้า ความรุนแรงต่อเด็ก แรงงานเด็ก child protection welfare"),
    "Social Welfare & Family Support": ("Indirect", "สวัสดิการสังคม การพัฒนาสังคมและความมั่นคงของมนุษย์ ครอบครัวรายได้น้อย ความยากจน ชุมชน social protection low-income families"),
}

PF4C_VECTORS_CACHE = {}

def get_pf4c_vectors(model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME):
    global PF4C_VECTORS_CACHE
    if not PF4C_VECTORS_CACHE:
        texts = [desc for tier, desc in PF4C_PILLARS.values()]
        if IS_OPENAI:
            response = openai_client.embeddings.create(input=texts, model=MODEL_NAME)
            vecs = [item.embedding for item in response.data]
        elif IS_BGE:
            embeddings = model.encode(texts, return_dense=True, return_sparse=False)
            vecs = embeddings['dense_vecs'].tolist()
        else:
            vecs = model.encode(texts).tolist()
        for i, key in enumerate(PF4C_PILLARS.keys()):
            PF4C_VECTORS_CACHE[key] = vecs[i]
    return PF4C_VECTORS_CACHE

def validate_and_route_item(item, db, doc_id, global_page, budget_year, department, model=None, IS_BGE=False, IS_OPENAI=False, openai_client=None, MODEL_NAME=None, dense_vec=None):
    from decimal import Decimal
    import numpy as np

    thai_text = item["thai_text"]
    numbers = item.get("numerical_data", [])

    is_table = item.get("is_table", False)
    row_data = item.get("row_data")

    if is_table and row_data:
        try:
            cols = list(row_data.keys())
            budget_val = None
            text_cells = []

            for col in cols:
                val = str(row_data[col]).strip()
                if not val or val == "None" or val == "nan": continue
                if re.match(r'^-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$', val):
                    budget_val = val
                else:
                    text_cells.append(val)

            if not budget_val: raise ValueError("No numeric budget value found in row")
            raw_num_str = budget_val.replace(',', '')
            raw_budget_val = float(raw_num_str)

            multiplier = 1.0
            text_lower = thai_text.replace(" ", "")
            if item.get("has_million_modifier", False) or "ล้านบาท" in text_lower or "หน่วย:ล้าน" in text_lower or "หน่วยล้าน" in text_lower:
                multiplier = 1000000.0

            budget_amount = Decimal(str(raw_budget_val)) * Decimal(str(multiplier))

            if len(text_cells) == 1:
                hierarchy_path = [department or "General Plan"]
                project_name = text_cells[0]
            elif len(text_cells) > 1:
                hierarchy_path = text_cells[:-1]
                project_name = text_cells[-1]
            else:
                hierarchy_path = [department or "Unknown"]
                project_name = "Unknown Project"

            strategic_plan = hierarchy_path[0] if hierarchy_path else "Unknown"
            hierarchy_breadcrumb = " | ".join(hierarchy_path)

            is_summary_row = False
            if re.match(r'^(?:รวม|รวมทั้งสิ้น|รวมงบประมาณ|รวมแผนงาน|รวมผลผลิต|รวมรายการ|รวมเงิน)', project_name) or \
               re.match(r'^(?:รวม|รวมทั้งสิ้น|รวมงบประมาณ|รวมแผนงาน|รวมผลผลิต|รวมรายการ|รวมเงิน)', thai_text):
                is_summary_row = True

            pf4c_pillar = "Non-Child"
            relevance_tier = "Unrelated"
            is_verified = False
            similarity_confidence = 0.0
            best_pillar = None

            if model and dense_vec is not None:
                pf4c_vecs = get_pf4c_vectors(model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME)
                max_sim = 0.0
                for pillar, p_vec in pf4c_vecs.items():
                    dot_product = np.dot(dense_vec, p_vec)
                    norm1 = np.linalg.norm(dense_vec)
                    norm2 = np.linalg.norm(p_vec)
                    sim = dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
                    if sim > max_sim:
                        max_sim = sim
                        best_pillar = pillar

                similarity_confidence = float(max_sim)
                explicit_keywords = ["เด็ก", "เยาวชน", "นักเรียน", "ทารก", "ปฐมวัย"]
                has_keyword = any(k in thai_text for k in explicit_keywords)

                if max_sim >= 0.52 or has_keyword:
                    pf4c_pillar = best_pillar or "Child Protection"
                    relevance_tier = PF4C_PILLARS.get(pf4c_pillar, ("Direct",))[0]
                elif 0.40 <= max_sim < 0.52:
                    pf4c_pillar = "Non-Child"
                    relevance_tier = "Unrelated"
                    pending = PendingReview(
                        document_id=doc_id,
                        page_number=global_page,
                        raw_text=thai_text,
                        extracted_numbers=numbers,
                        reason=f"Borderline Child Relevance ({max_sim:.2f} match to {best_pillar})"
                    )
                    db.add(pending)
                else:
                    pf4c_pillar = "Non-Child"
                    relevance_tier = "Unrelated"

            structured_item = BudgetLineItem(
                document_id=doc_id,
                page_number=global_page,
                fiscal_year=budget_year or 2024,
                ministry=department or "Unknown",
                strategic_plan=strategic_plan,
                hierarchy_path=hierarchy_path,
                hierarchy_breadcrumb=hierarchy_breadcrumb,
                project_name=project_name,
                pf4c_pillar=pf4c_pillar,
                relevance_tier=relevance_tier,
                similarity_confidence=similarity_confidence,
                is_summary_row=is_summary_row,
                is_verified=is_verified,
                budget_amount=budget_amount,
                enriched_context=thai_text
            )
            db.add(structured_item)
            return True, structured_item

        except Exception as e:
            pending = PendingReview(
                document_id=doc_id,
                page_number=global_page,
                raw_text=thai_text,
                extracted_numbers=numbers,
                reason=f"Validation failed: {str(e)}"
            )
            db.add(pending)
            return False, pending

    fallback_item = BudgetLineItem(
        document_id=doc_id,
        page_number=global_page,
        fiscal_year=budget_year or 2024,
        ministry=department or "Unknown",
        budget_amount=0.0,
        enriched_context=thai_text
    )
    db.add(fallback_item)
    return True, fallback_item

def save_embeddings_to_db(db, doc_id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year=None, department=None):
    texts_to_embed = [item["thai_text"][:2000] for item in extracted_data]
    for i, item in enumerate(extracted_data):
        item["thai_text"] = texts_to_embed[i]

    if IS_OPENAI:
        batch_size = 100
        dense_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            response = openai_client.embeddings.create(input=batch, model=MODEL_NAME)
            dense_vecs.extend([item.embedding for item in response.data])
        sparse_vecs = [{}] * len(dense_vecs)
    elif IS_BGE:
        batch_size = 100
        dense_vecs = []
        sparse_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            embeddings = model.encode(batch, return_dense=True, return_sparse=True, return_colbert_vecs=False)
            dense_vecs.extend(embeddings['dense_vecs'].tolist())
            for weight_dict in embeddings['lexical_weights']:
                clean_dict = {str(k): float(v) for k, v in weight_dict.items()}
                sparse_vecs.append(clean_dict)
    else:
        batch_size = 100
        dense_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            batch_dense = model.encode(batch).tolist()
            dense_vecs.extend(batch_dense)
        sparse_vecs = [{}] * len(dense_vecs)

    for i, item in enumerate(extracted_data):
        global_page = (start_page - 1) + item.get("page_number", 1)
        vec = dense_vecs[i] if i < len(dense_vecs) else None
        handled, created_item = validate_and_route_item(item, db, doc_id, global_page, budget_year, department, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, vec)

        budget_item = BudgetItem(
            document_id=doc_id,
            page_number=global_page,
            bounding_box=item.get("bounding_box"),
            thai_text=item["thai_text"],
            numerical_data=item.get("numerical_data", [])
        )
        db.add(budget_item)

        if handled and isinstance(created_item, BudgetLineItem):
            db.flush()
            embedding_entry = SemanticEmbedding(
                budget_line_item_id=created_item.id,
                vector=dense_vecs[i],
                sparse_weights=sparse_vecs[i]
            )
            db.add(embedding_entry)

    db.commit()
    if not IS_OPENAI:
        del texts_to_embed, dense_vecs, sparse_vecs

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", type=str)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--department", type=str, default=None)
    parser.add_argument("--type", type=str, default=None)
    parser.add_argument("--chunk_size", type=int, default=50)
    args = parser.parse_args()
    process_file(args.file_path, budget_year=args.year, department=args.department, doc_type=args.type, chunk_size=args.chunk_size)
