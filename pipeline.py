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
from models import SessionLocal, RawDocument, BudgetItem, SemanticEmbedding, PendingReview, BudgetLineItem, PF4CCategory
from io import StringIO
import tempfile
import time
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

def clean_thai_pdf_text(text: str) -> str:
    """Repairs common Thai PDF glyph/kerning corruption (shifted tone marks, broken Sara Am, spurious spaces)."""
    if not isinstance(text, str) or not text:
        return text
    # Repair any previously shifted "ติ้ดา น" -> "ติด้าน"
    text = text.replace("ชาติ้ดา น", "ชาติด้าน").replace("ชาติ้ด้าน", "ชาติด้าน")
    # 1. Fix tone mark misplaced after Mai Han-Akat + final consonant (e.g. "มัน่ คง" -> "มั่นคง", "ยั่ งยืน" -> "ยั่งยืน")
    # Run BEFORE Rule 2 and only when the consonant is not followed by another vowel
    text = re.sub(r'([\u0e01-\u0e2e]\u0e31)([กงดนบมยรลว])([\u0e48-\u0e4b])\s*(?![\u0e30-\u0e3a])', r'\1\3\2', text)
    # 2. Fix tone mark misplaced after Sara Aa (e.g. "ดา้ น" -> "ด้าน", "สร้า ง" -> "สร้าง")
    text = re.sub(r'([\u0e01-\u0e2e])า([\u0e48-\u0e4b])\s*([กงดนบมยรลว])', r'\1\2า\3', text)
    text = re.sub(r'([\u0e01-\u0e2e])า([\u0e48-\u0e4b])', r'\1\2า', text)
    # 3. Fix spurious space before upper/tone mark (e.g. "ตัวชี้ว ัด" -> "ตัวชี้วัด")
    text = re.sub(r'([\u0e01-\u0e2e])\s+([\u0e31\u0e34-\u0e3a\u0e47-\u0e4e])', r'\1\2', text)
    # 4. Fix spurious space immediately after a tone mark / upper vowel inside a syllable
    # (e.g. "ล้ านบาท" -> "ล้านบาท", "มั่ นคง" -> "มั่นคง", "ยั่ งยืน" -> "ยั่งยืน", "ข้ อมูล" -> "ข้อมูล", "ครบถ้ วน" -> "ครบถ้วน", "ท้ องถิ่น" -> "ท้องถิ่น", "แวดล้ อม" -> "แวดล้อม", "สินค้ า" -> "สินค้า", "ฟื้ นฟู" -> "ฟื้นฟู", "เข้ า" -> "เข้า")
    text = re.sub(
        r'([\u0e01-\u0e2e][\u0e31\u0e34-\u0e37]?[\u0e48-\u0e4b])\s+(?=า|าน|นคง|งยืน|อมูล|วน|องถิ่น|อม|นฟู|วถึง)',
        r'\1',
        text
    )
    # 5. Fix broken Sara Am "ำ" decomposed into "<consonant> า" (e.g. "จ าแนก" -> "จำแนก", "ด าเนิน" -> "ดำเนิน", "ส านักงาน" -> "สำนักงาน", "ก าหนด" -> "กำหนด", "ต าบล" -> "ตำบล", "อ านาจ" -> "อำนาจ", "ประจ า" -> "ประจำ", "น าไป" -> "นำไป", "ชั้นน า" -> "ชั้นนำ", "ท าลาย" -> "ทำลาย")
    text = re.sub(
        r'(?<![\u0e01-\u0e2e])(ประจ|แนะน|ผู้น|ชั้นน|[จดสกทนตอคลบพยรห])\s+า(?=แนก|นวน|เนิน|นักงาน|เร็จ|เนา|รวจ|คัญ|หนด|จัด|กับ|ลาย|งาน|เนียบ|ไป|บล|รวจ|แหน่ง|นาจ|เภอ|นวย|ขอ|ดับ|คลอง|บัด|รุง|\b|\s|$)',
        r'\1ำ',
        text
    )
    text = re.sub(r'รายการค่า\s+ด\s*าเนินการ', 'รายการค่าดำเนินการ', text)
    # 6. Fix common dropped tone/vowel words from Budget Bureau PDFs
    replacements = {
        "เป าหมาย": "เป้าหมาย",
        "เปาหมาย": "เป้าหมาย",
        "เป น": "เป็น",
        "เข มแข็ง": "เข้มแข็ง",
        "เข  มแข็ง": "เข้มแข็ง",
        "การเรียนรู": "การเรียนรู้",
        "เงินรายได": "เงินรายได้",
        "ผู ประสบภัย": "ผู้ประสบภัย",
        "ทรัพยากรน้า": "ทรัพยากรน้ำ",
        "พ . ศ .": "พ.ศ.",
        "( จปฐ ./ กชช . 2 ค )": "(จปฐ./กชช. 2ค)",
    }
    for old, new in replacements.items():
        if old in text:
            text = text.replace(old, new)
    return thai_normalize(text)

def is_numeric_budget_str(val: str) -> bool:
    if not isinstance(val, str):
        return False
    cleaned = re.sub(r'(?:ล้านบาท|บาท|\*)', '', val).strip()
    return bool(re.match(r'^-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$', cleaned))

def is_non_budget_kpi_row(row_dict: dict) -> bool:
    """Returns True if the table/row is a non-budget KPI table, Section 5 MTEF/Funding Source table, or Section 7 Multi-Year Commitment table."""
    cols_joined = " ".join(str(k) for k in row_dict.keys()).replace(" ", "")
    # Exclude Section 3 (KPIs), Section 5 (เป้าหมายการให้บริการ / ประมาณการรายจ่ายล่วงหน้า), and Section 7 (ผูกพันข้ามปี / multi-year columns like "ปี2572-จบ")
    if (
        "เป้าหมายการให้บริการ" in cols_joined
        or "เปาหมายการให้บริการ" in cols_joined
        or "ประมาณการรายจ่ายล่วงหน้า" in cols_joined
        or "ผูกพันข้ามปี" in cols_joined
        or "-จบ" in cols_joined
        or "เงินนอก.งบประมาณ" in cols_joined
    ):
        return True
    if ("ตัวชี้วัด" in cols_joined or "ค่าเป้าหมาย" in cols_joined or "ค่าเปาหมาย" in cols_joined or "ผลสัมฤทธิ์" in cols_joined) and "งบประมาณ" not in cols_joined:
        return True
    # Mixed table where a unit column specifies non-Baht unit
    for col, val in row_dict.items():
        if "หน่วยนับ" in str(col).replace(" ", ""):
            unit_str = str(val).replace(" ", "").strip()
            if unit_str and "บาท" not in unit_str:
                return True
    val_joined = " ".join(str(v) for v in row_dict.values())
    if re.search(r'ตัวชี้วัด\s*:', val_joined):
        return True
    return False

def condition_budget_dataframe(df: pd.DataFrame, last_hierarchy_values: dict) -> tuple[pd.DataFrame, dict]:
    df.columns = [clean_thai_pdf_text(str(c)).strip() if isinstance(c, str) else c for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(r'<br/?>|<br>', '\n', regex=True)
            df[col] = df[col].apply(lambda x: clean_thai_pdf_text(x) if isinstance(x, str) else x)

    # Identify numeric columns vs text columns before splitting
    num_col_flags = {}
    for col in df.columns:
        col_series = df[col].replace({"": np.nan, "None": np.nan, "-": np.nan}).dropna()
        if len(col_series) > 0:
            matches = col_series.astype(str).apply(
                lambda s: bool(re.search(r'\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+', s))
            )
            num_col_flags[col] = (matches.mean() > 0.5)
        else:
            num_col_flags[col] = False

    def smart_split_cell(val):
        if not isinstance(val, str):
            return val
        val_strip = val.strip()
        if not val_strip:
            return val_strip
        if '\n' in val_strip:
            lines = [line.strip() for line in val_strip.split('\n') if line.strip()]
            if len(lines) > 1:
                return lines
        # Space-separated numbers (including commas, e.g. "1,322.9210 52.3592")
        num_spaced_pattern = r'^(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?\s+)+-?\d{1,3}(?:,\d{3})*(?:\.\d+)?$'
        if re.match(num_spaced_pattern, val_strip):
            return [v.strip() for v in val_strip.split() if v.strip()]
        # Split multiple merged strategy phrases (e.g. "ยุทธศาสตร์ด้านความมั่นคง ยุทธศาสตร์ด้านการสร้าง...")
        strat_parts = [p.strip() for p in re.split(r'\s+(?=ยุทธศาสตร์(?:ชาติ)?ด้าน)', val_strip) if p.strip()]
        if len(strat_parts) > 1:
            return strat_parts
        # Split on bullet hyphen "- " while PRESERVING "- " at the start of each bullet item
        if '-' in val_strip and not is_numeric_budget_str(val_strip):
            parts = [p.strip() for p in re.split(r'(?:^|\s+)(?=-\s*[^\d\s-])', val_strip) if p.strip()]
            if len(parts) > 1:
                return parts
        return val_strip

    for col in df.columns:
        df[col] = df[col].apply(smart_split_cell)

    # Reconcile multi-line wrapped bullets and merged boundary rows across adjacent rows
    plan_cols = [c for c in df.columns if "แผนงาน" in str(c) and not num_col_flags.get(c, False)]
    budget_cols = [c for c in df.columns if num_col_flags.get(c, False)]
    if plan_cols and len(budget_cols) == 1:
        p_col = plan_cols[-1]
        b_col = budget_cols[0]
        rows = df.to_dict(orient="records")
        for i in range(len(rows)):
            p_val = rows[i][p_col]
            b_val = rows[i][b_col]
            p_list = p_val if isinstance(p_val, list) else ([p_val] if p_val else [])
            b_list = b_val if isinstance(b_val, list) else ([b_val] if b_val else [])

            # Case 0: Two boundary rows merged into one (2 plans + 2 budget numbers)
            if len(p_list) == 2 and len(b_list) == 2:
                # Check if strategy allocation column split into 2 different strategies
                strat_alloc_cols = [c for c in df.columns if "ยุทธศาสตร์การจัดสรร" in str(c)]
                nat_strat_cols = [c for c in df.columns if "ยุทธศาสตร์ชาติ" in str(c) and "แผนแม่บท" not in str(c)]
                master_plan_cols = [c for c in df.columns if "แผนแม่บท" in str(c)]

                if strat_alloc_cols and nat_strat_cols:
                    sa_val = rows[i][strat_alloc_cols[0]]
                    ns_col = nat_strat_cols[0]
                    ns_val = rows[i][ns_col]
                    if isinstance(sa_val, list) and len(sa_val) == 2 and sa_val[0] != sa_val[1] and not isinstance(ns_val, list):
                        # First item belongs to previous National Strategy (blank -> ffill), second item starts the new National Strategy
                        prev_ns = rows[i - 1][ns_col] if i > 0 else ""
                        if isinstance(prev_ns, list):
                            prev_ns = prev_ns[-1]
                        rows[i][ns_col] = [prev_ns or "", ns_val]

                if master_plan_cols:
                    mp_col = master_plan_cols[0]
                    mp_val = rows[i][mp_col]
                    if isinstance(mp_val, str) and " " in mp_val.strip():
                        mp_tokens = mp_val.strip().split()
                        if len(mp_tokens) == 2:
                            rows[i][mp_col] = mp_tokens

            # Case A: First segment of current row does NOT start with '-' -> continuation of previous row's plan
            if i > 0 and p_list and not p_list[0].startswith('-'):
                prev_p = rows[i - 1][p_col]
                prev_p_list = prev_p if isinstance(prev_p, list) else ([prev_p] if prev_p else [])
                prev_b = rows[i - 1][b_col]
                prev_b_len = len(prev_b) if isinstance(prev_b, list) else (1 if prev_b else 0)
                if prev_p_list and prev_p_list[-1].startswith('-'):
                    if len(p_list) > len(b_list):
                        continuation = p_list.pop(0)
                        prev_p_list[-1] = f"{prev_p_list[-1]} {continuation}".strip()
                        rows[i - 1][p_col] = prev_p_list if len(prev_p_list) > 1 else prev_p_list[0]
                        rows[i][p_col] = p_list if len(p_list) > 1 else (p_list[0] if p_list else "")
                    elif len(prev_p_list) > prev_b_len:
                        overflow_plan = prev_p_list.pop(-1)
                        p_list[0] = f"{overflow_plan} {p_list[0]}".strip()
                        rows[i - 1][p_col] = prev_p_list if len(prev_p_list) > 1 else prev_p_list[0]
                        rows[i][p_col] = p_list if len(p_list) > 1 else p_list[0]

            # Case B: Previous row had an extra '-' item at the end and current row starts with identical/overlapping text
            if i > 0 and p_list and isinstance(rows[i - 1][p_col], list):
                prev_p_list = rows[i - 1][p_col]
                prev_b = rows[i - 1][b_col]
                prev_b_len = len(prev_b) if isinstance(prev_b, list) else (1 if prev_b else 0)
                if len(prev_p_list) > prev_b_len and p_list:
                    extra_item = prev_p_list[-1].lstrip('- ').strip()
                    curr_first = p_list[0].lstrip('- ').strip()
                    if extra_item == curr_first or extra_item in curr_first or curr_first in extra_item:
                        prev_p_list.pop(-1)
                        if not p_list[0].startswith('-'):
                            p_list[0] = f"- {curr_first}"
                        rows[i - 1][p_col] = prev_p_list if len(prev_p_list) > 1 else prev_p_list[0]
                        rows[i][p_col] = p_list if len(p_list) > 1 else p_list[0]

        df = pd.DataFrame(rows, columns=df.columns)

    def pad_row_lists(row):
        max_len = 1
        for val in row:
            if isinstance(val, list):
                max_len = max(max_len, len(val))
        padded_row = []
        for col_name, val in row.items():
            is_num_col = num_col_flags.get(col_name, False)
            if isinstance(val, list):
                padded_row.append(val + [np.nan] * (max_len - len(val)))
            elif is_num_col:
                # Never duplicate a single budget number across multiple split rows
                padded_row.append([val] + [np.nan] * (max_len - 1))
            else:
                padded_row.append([val] * max_len)
        return pd.Series(padded_row, index=row.index)

    df = df.apply(pad_row_lists, axis=1)
    df = df.explode(list(df.columns)).reset_index(drop=True)
    df = df.replace({np.nan: "", "None": ""})

    text_cols = [col for col in df.columns if not num_col_flags.get(col, False)]

    if last_hierarchy_values.get("num_cols") == len(df.columns) and not df.empty:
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

def should_process_pdf_page(page_text: str) -> bool:
    """Fast pypdf pre-check to skip non-budget, TOC, KPI, Section 5, and Section 7 pages before heavy OCR/table parsing."""
    if not page_text or not page_text.strip():
        return False
    compact = thai_normalize(page_text).replace(" ", "").replace("\n", "")
    # Must contain at least one numeric amount (e.g., 1,234 or 12.34)
    if not re.search(r'\d{1,3}(?:,\d{3})+|\d+\.\d{2,4}', compact):
        return False
    # Skip Table of Contents
    if "สารบัญ" in compact and "หน้า" in compact:
        return False
    # Skip Section 5 (เป้าหมายการให้บริการกระทรวง... จำแนกตามแหล่งเงิน / ประมาณการรายจ่ายล่วงหน้า)
    if "เป้าหมายการให้บริการกระทรวง" in compact or "เปาหมายการให้บริการกระทรวง" in compact or "ประมาณการรายจ่ายล่วงหน้า" in compact:
        return False
    # Skip Section 7 (รายการผูกพันข้ามปีงบประมาณ)
    if "รายการผูกพันข้ามปี" in compact or "ผูกพันข้ามปีงบประมาณ" in compact:
        return False
    # Skip Section 3 pure KPI pages (ผลสัมฤทธิ์หรือประโยชน์ที่คาดว่าจะได้รับ without ล้านบาท)
    if "ผลสัมฤทธิ์หรือประโยชน์ที่คาดว่าจะได้รับ" in compact and "ล้านบาท" not in compact:
        return False
    # Skip standalone economic expense summary pages (จำแนกตามงบรายจ่าย without แผนงาน/ผลผลิต/โครงการ)
    if "จำแนกตามงบรายจ่าย" in compact and not any(k in compact for k in ("แผนงาน", "ผลผลิต", "โครงการ")):
        return False
    return True

def classify_row_granularity(project_name: str, row_dict: dict, is_summary_row: bool) -> str:
    """Classifies the hierarchy granularity of a budget row to prevent double-counting across an 850-page book."""
    if is_summary_row:
        return "ministry_summary"
    cols_joined = " ".join(str(k) for k in row_dict.keys()).replace(" ", "")
    p_clean = project_name.lstrip("- ").strip()
    # Expense sub-breakdown (salary, rent, utilities, operating/capital headers)
    expense_prefixes = (
        "งบบุคลากร", "งบดำเนินงาน", "งบด าเนินงาน", "งบลงทุน", "งบรายจ่ายอื่น",
        "เงินเดือน", "ค่าจ้างประจำ", "ค่าจ้างชั่วคราว", "ค่าตอบแทน", "ค่าใช้สอย",
        "ค่าวัสดุ", "ค่าสาธารณูปโภค", "ค่าเช่า", "ค่าครุภัณฑ์", "ค่าที่ดินและสิ่งก่อสร้าง"
    )
    if any(p_clean.startswith(ep) or re.match(rf'^\d+(?:\.\d+)*\s*{ep}', p_clean) for ep in expense_prefixes):
        return "expense_detail"
    # Specific Output / Project / Main Activity (Pages 30-850 detailed level)
    if any(k in p_clean for k in ("ผลผลิต", "โครงการ", "กิจกรรมหลัก", "เงินอุดหนุน")):
        return "project_output"
    # Ministry-level Strategy/Master Plan/Department summary tables (First 10-20 pages)
    if any(k in cols_joined for k in ("ยุทธศาสตร์ชาติ", "แผนแม่บท", "หมุดหมาย", "ประเภทงบประมาณรายจ่าย")):
        return "plan_rollup"
    if p_clean.startswith("แผนงาน"):
        return "plan_rollup"
    return "project_output"

def extract_chunks_from_docling_result(doc_result, raw_tables_map, page_map: dict = None, base_page_num=1, model_name="BAAI/bge-m3", is_openai=False) -> List[Dict[str, Any]]:
    extracted_data = []
    tokenizer_name = model_name if not is_openai else "sentence-transformers/all-MiniLM-L6-v2"
    chunker = HybridChunker(tokenizer=tokenizer_name)
    seen_table_refs = set()

    page_texts_by_no = {}
    for text_item in doc_result.document.texts:
        prov = next(iter(text_item.prov)) if text_item.prov else None
        if prov and text_item.text:
            page_texts_by_no.setdefault(prov.page_no, []).append(thai_normalize(text_item.text.strip()))

    page_contexts = {}
    page_million_flags = {}
    for p_no, t_list in page_texts_by_no.items():
        joined_compact = "".join(t_list).replace(" ", "")
        if "ล้านบาท" in joined_compact:
            page_contexts[p_no] = "หน่วย : ล้านบาท"
            page_million_flags[p_no] = True
        elif "หน่วย:บาท" in joined_compact:
            page_contexts[p_no] = "หน่วย : บาท"
            page_million_flags[p_no] = False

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

        # Only store data related to budget tables (skip non-table prose/headers)
        if not is_table or table_ref not in raw_tables_map:
            continue

        if table_ref in seen_table_refs:
            continue
        seen_table_refs.add(table_ref)

        table_metadata = raw_tables_map[table_ref]
        df = table_metadata["df"]
        has_million_modifier = table_metadata.get("has_million_modifier", False) or page_million_flags.get(page_num, False)
        real_page_num = page_map.get(page_num, base_page_num + (page_num - 1)) if page_map else (base_page_num + (page_num - 1))

        for index, row in df.iterrows():
            row_data = row.to_dict()
            if is_non_budget_kpi_row(row_data):
                continue

            row_items = []
            has_numeric_budget = False
            for col in df.columns:
                val = str(row[col]).strip()
                if val and val != "None":
                    row_items.append(f"{col}: {val}")
                    if is_numeric_budget_str(val):
                        has_numeric_budget = True

            if not row_items or not has_numeric_budget:
                continue

            semantic_string = " | ".join(row_items)
            semantic_string = thai_normalize(semantic_string)

            if page_num in page_contexts:
                semantic_string += f" | บริบทหน้า: {page_contexts[page_num]}"

            found_numbers = re.findall(r'\b\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?\b', semantic_string)

            extracted_data.append({
                "page_number": real_page_num,
                "thai_text": semantic_string,
                "numerical_data": found_numbers,
                "bounding_box": bbox,
                "is_table": True,
                "has_million_modifier": has_million_modifier,
                "row_data": row_data
            })

    return extracted_data

def extract_tables_from_batch(converter: DocumentConverter, file_path: str, start_page: int, end_page: int, model_name: str, is_openai: bool, shared_hierarchy_state: dict = None) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    import tempfile
    from pypdf import PdfReader, PdfWriter
    import uuid
    import os

    print(f"Pre-checking pages {start_page}-{end_page}...")
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, f"chunk_{uuid.uuid4().hex}.pdf")

    extracted_data = []
    raw_tables_data = []
    try:
        reader = PdfReader(file_path)
        writer = PdfWriter()
        page_map = {}
        local_idx = 1

        for i in range(start_page - 1, end_page):
            raw_page_text = reader.pages[i].extract_text() or ""
            if should_process_pdf_page(raw_page_text):
                writer.add_page(reader.pages[i])
                page_map[local_idx] = i + 1
                local_idx += 1
            else:
                print(f"  [Fast Skip] Page {i + 1} skipped (non-budget / KPI / MTEF / TOC page)")

        if not page_map:
            print(f"All pages in range {start_page}-{end_page} were non-budget. Skipping OCR batch.")
            return [], []

        print(f"Converting {len(page_map)} budget pages in range {start_page}-{end_page}...")
        with open(temp_path, "wb") as temp_pdf:
            writer.write(temp_pdf)

        doc_result = converter.convert(temp_path)

        if shared_hierarchy_state is None:
            if not hasattr(converter, "last_hierarchy_values"):
                converter.last_hierarchy_values = {"num_cols": 0, "cols": {}}
            shared_hierarchy_state = converter.last_hierarchy_values

        raw_tables_map = {}
        for table in doc_result.document.tables:
            page_num = next(iter(table.prov)).page_no if table.prov else 1
            real_page_num = page_map.get(page_num, start_page + (page_num - 1))
            has_million_modifier = False

            df = table.export_to_dataframe()
            df, shared_hierarchy_state = condition_budget_dataframe(df, shared_hierarchy_state)
            converter.last_hierarchy_values = shared_hierarchy_state

            raw_tables_data.append({
                "page": real_page_num,
                "table_json": df.to_json(orient="records"),
                "table_html": table.export_to_html()
            })

            if hasattr(table, 'get_ref'):
                df_dedup = df.drop_duplicates()
                raw_tables_map[table.get_ref().cref] = {
                    "df": df_dedup,
                    "has_million_modifier": has_million_modifier
                }

        extracted_data = extract_chunks_from_docling_result(doc_result, raw_tables_map, page_map=page_map, base_page_num=start_page, model_name=model_name, is_openai=is_openai)

    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                print(f"Warning: Could not remove temporary chunk file {temp_path}: {e}")

    return extracted_data, raw_tables_data

def extract_with_llamaparse(file_path: str, start_page: int, end_page: int, shared_hierarchy_state: dict = None) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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

    print(f"Pre-checking and slicing pages {start_page}-{end_page} for LlamaParse...")
    uploads_dir = os.path.join(os.getcwd(), "uploads")
    os.makedirs(uploads_dir, exist_ok=True)
    temp_path = os.path.join(uploads_dir, f"llamaparse_{uuid.uuid4().hex}.pdf")

    extracted_data = []
    raw_tables_data = []
    try:
        reader = PdfReader(file_path)
        writer = PdfWriter()
        page_map = {}
        local_idx = 0
        for i in range(start_page - 1, min(end_page, len(reader.pages))):
            raw_page_text = reader.pages[i].extract_text() or ""
            if should_process_pdf_page(raw_page_text):
                writer.add_page(reader.pages[i])
                page_map[local_idx] = i + 1
                local_idx += 1
            else:
                print(f"  [Fast Skip] Page {i + 1} skipped before LlamaParse upload")

        if not page_map:
            return [], []

        with open(temp_path, "wb") as temp_pdf:
            writer.write(temp_pdf)

        print(f"Uploading {len(page_map)}-page slice to LlamaParse...")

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
            return [], []

        if shared_hierarchy_state is None:
            shared_hierarchy_state = {"num_cols": 0, "cols": {}}

        for doc_idx, doc in enumerate(documents):
            text = doc.text
            page_num = page_map.get(doc_idx, start_page + doc_idx)

            table_pattern = r'(\|.*?\|\n\|[-| :]+\|\n(?:\|.*?\|\n)+)'
            tables = re.findall(table_pattern, text)

            text_compact = thai_normalize(text).replace(" ", "")
            has_million_modifier = "ล้านบาท" in text_compact or "หน่วย:ล้าน" in text_compact or "หน่วยล้าน" in text_compact

            for table_md in tables:
                try:
                    df = pd.read_csv(StringIO(table_md), sep='|').dropna(how='all', axis=1).dropna(how='all', axis=0)
                    df.columns = [col.strip() if isinstance(col, str) else col for col in df.columns]
                    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

                    df, shared_hierarchy_state = condition_budget_dataframe(df, shared_hierarchy_state)

                    raw_tables_data.append({
                        "page": page_num,
                        "table_json": df.to_json(orient="records"),
                        "table_html": None
                    })

                    for index, row in df.iterrows():
                        row_dict = row.to_dict()
                        if is_non_budget_kpi_row(row_dict):
                            continue

                        row_items = []
                        has_numeric_budget = False
                        for col in df.columns:
                            if "Unnamed" in str(col):
                                continue
                            val = str(row[col]).strip()
                            if val and val != "None" and val != "nan" and not set(val).issubset({'-', ' '}):
                                row_items.append(f"{col}: {val}")
                                if is_numeric_budget_str(val):
                                    has_numeric_budget = True

                        if not row_items or not has_numeric_budget:
                            continue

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
                            "row_data": row_dict
                        })
                except Exception as e:
                    print(f"Failed to parse a LlamaParse table: {e}")

        return extracted_data, raw_tables_data
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

def process_file(file_path: str, budget_year: int = None, department: str = None, doc_type: str = None, chunk_size: int = 25, stop_event=None):
    model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME = get_model()

    db = SessionLocal()
    extraction_engine = (os.getenv("PARSER_BACKEND") or os.getenv("EXTRACTION_ENGINE") or "docling").lower()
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
    shared_hierarchy_state = {"num_cols": 0, "cols": {}}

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
                extracted_data, raw_tables = extract_with_llamaparse(file_path, start_page, end_page, shared_hierarchy_state=shared_hierarchy_state)
            else:
                extracted_data, raw_tables = extract_tables_from_batch(converter, file_path, start_page, end_page, MODEL_NAME, IS_OPENAI, shared_hierarchy_state=shared_hierarchy_state)

            all_raw_tables.extend(raw_tables)

            if not extracted_data:
                continue

            save_embeddings_to_db(db, raw_doc.id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
            total_extracted += len(extracted_data)

            import gc
            gc.collect()

    else:
        if extraction_engine == "llamaparse":
             extracted_data, raw_tables = extract_with_llamaparse(file_path, 1, 1, shared_hierarchy_state=shared_hierarchy_state)
             all_raw_tables.extend(raw_tables)
             if extracted_data:
                 save_embeddings_to_db(db, raw_doc.id, extracted_data, 1, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year, department)
                 total_extracted += len(extracted_data)
        else:
            doc_result = converter.convert(file_path)
            raw_tables_map = {}
            for table in doc_result.document.tables:
                page_num = next(iter(table.prov)).page_no if table.prov else 1
                has_million_modifier = False

                df = table.export_to_dataframe()
                df, shared_hierarchy_state = condition_budget_dataframe(df, shared_hierarchy_state)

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
    "Early Childhood Development": ("Direct", 1.0, "พัฒนาการเด็กปฐมวัย เงินอุดหนุนเพื่อการเลี้ยงดูเด็กแรกเกิด ศูนย์พัฒนาเด็กเล็ก นมโรงเรียน โภชนาการเด็ก ทารก ปฐมวัย early childhood care grant"),
    "Education": ("Direct", 1.0, "การศึกษาขั้นพื้นฐาน โรงเรียน นักเรียน ทุนการศึกษา การเรียนรู้ เด็กพิการเรียนร่วม สื่อการเรียน อาหารกลางวันนักเรียน basic education school students"),
    "Maternal & Child Health": ("Direct", 1.0, "อนามัยแม่และเด็ก สุขภาพเด็ก วัคซีนเด็ก ทารกแรกเกิด โรคในเด็ก กุมารเวชกรรม มารดาตั้งครรภ์ สุขภาพจิตเด็กและวัยรุ่น maternal and child health immunization"),
    "Child Protection": ("Direct", 1.0, "การคุ้มครองเด็ก สวัสดิภาพเด็กและเยาวชน การค้ามนุษย์ เด็กกำพร้า ความรุนแรงต่อเด็ก แรงงานเด็ก เด็กเปราะบาง ยุติธรรมสำหรับเด็ก child protection welfare trafficking"),
    "Child & Family Poverty": ("Indirect", 0.30, "การแก้ไขปัญหาความยากจน ครัวเรือนยากจน ครอบครัวเปราะบาง สวัสดิการแห่งรัฐ เศรษฐกิจฐานราก รายได้ครัวเรือน หนี้สินครัวเรือน poverty alleviation low-income households"),
    "Social Welfare & Community Support": ("Indirect", 0.20, "สวัสดิการสังคม การพัฒนาสังคมและความมั่นคงของมนุษย์ ชุมชนเข้มแข็ง ความปลอดภัยในชีวิตและทรัพย์สิน การจัดการภัยพิบัติ social protection community welfare"),
}

PF4C_VECTORS_CACHE = {}

def load_active_pf4c_categories(db=None) -> Dict[str, tuple]:
    """Loads active PF4C categories, tiers, weights, and keywords from DB (falling back to PF4C_PILLARS)."""
    close_db = False
    if db is None:
        db = SessionLocal()
        close_db = True
    try:
        cats = db.query(PF4CCategory).filter(PF4CCategory.is_active == True).all()
        if cats:
            return {c.name: (c.relevance_tier, float(c.default_weight), c.keywords) for c in cats}
    except Exception:
        pass
    finally:
        if close_db:
            db.close()
    return PF4C_PILLARS

def clear_pf4c_cache():
    global PF4C_VECTORS_CACHE
    PF4C_VECTORS_CACHE = {}

def get_pf4c_vectors(model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, db=None):
    global PF4C_VECTORS_CACHE
    active_cats = load_active_pf4c_categories(db)
    cache_key = tuple((k, v[2]) for k, v in active_cats.items())
    if PF4C_VECTORS_CACHE.get("_key") != cache_key:
        texts = [desc for _, _, desc in active_cats.values()]
        if IS_OPENAI:
            response = openai_client.embeddings.create(input=texts, model=MODEL_NAME)
            vecs = [item.embedding for item in response.data]
        elif IS_BGE:
            embeddings = model.encode(texts, return_dense=True, return_sparse=False)
            vecs = embeddings['dense_vecs'].tolist()
        else:
            vecs = model.encode(texts).tolist()
        PF4C_VECTORS_CACHE = {"_key": cache_key, "vecs": {k: vecs[i] for i, k in enumerate(active_cats.keys())}}
    return PF4C_VECTORS_CACHE["vecs"], active_cats

def validate_and_route_item(item, db, doc_id, global_page, budget_year, department, model=None, IS_BGE=False, IS_OPENAI=False, openai_client=None, MODEL_NAME=None, dense_vec=None):
    from decimal import Decimal
    import numpy as np

    thai_text = item["thai_text"]
    numbers = item.get("numerical_data", [])

    is_table = item.get("is_table", False)
    row_data = item.get("row_data")

    if is_table and row_data:
        if is_non_budget_kpi_row(row_data):
            return False, None

        try:
            cols = list(row_data.keys())
            budget_val = None
            explicit_cell_unit = None
            text_cells = []
            target_year_str = str(budget_year) if budget_year else None

            # Check if table has explicit year columns (e.g. ปี 2568, ปี 2569)
            year_cols = [c for c in cols if re.search(r'25[5-9]\d', str(c))]

            for col in cols:
                val = str(row_data[col]).strip()
                if not val or val == "None" or val == "nan" or val == "-":
                    continue
                col_years = re.findall(r'25[5-9]\d', str(col))
                # If this column is for a specific fiscal year that does NOT match the document's target year, ignore it
                if col_years and target_year_str and target_year_str not in col_years:
                    continue

                if is_numeric_budget_str(val):
                    # In cross-tab tables with 'รวมทั้งสิ้น', keep the first (total) numeric column rather than overwriting with sub-columns
                    if budget_val is not None and year_cols == [] and "รวม" in str(cols[0]) + str(cols[1] if len(cols) > 1 else ""):
                        continue
                    if "ล้านบาท" in val:
                        explicit_cell_unit = "million_baht"
                    elif "บาท" in val:
                        explicit_cell_unit = "baht"
                    budget_val = re.sub(r'(?:ล้านบาท|บาท|\*)', '', val).strip()
                elif val in ("บาท", "ล้านบาท"):
                    explicit_cell_unit = "million_baht" if val == "ล้านบาท" else "baht"
                else:
                    text_cells.append(val)

            if not budget_val:
                return False, None
            raw_num_str = budget_val.replace(',', '')
            raw_budget_val = float(raw_num_str)
            if raw_budget_val <= 0:
                return False, None

            multiplier = 1.0
            original_unit = "บาท"
            text_lower = thai_text.replace(" ", "")
            if explicit_cell_unit == "baht":
                multiplier = 1.0
                original_unit = "บาท"
            elif explicit_cell_unit == "million_baht" or item.get("has_million_modifier", False) or "ล้านบาท" in text_lower or "หน่วย:ล้าน" in text_lower or "หน่วยล้าน" in text_lower:
                multiplier = 1000000.0
                original_unit = "ล้านบาท"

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
            if re.match(r'^(?:รวม|รวมทั้งสิ้น|รวมงบประมาณ|รวมแผนงาน|รวมผลผลิต|รวมรายการ|รวมเงิน|งบประมาณรายจ่าย)', project_name.lstrip("- ").strip()) or \
               re.match(r'^(?:รวม|รวมทั้งสิ้น|รวมงบประมาณ|รวมแผนงาน|รวมผลผลิต|รวมรายการ|รวมเงิน)', thai_text):
                is_summary_row = True

            granularity_level = classify_row_granularity(project_name, row_data, is_summary_row)
            # Skip salary/rent/utility sub-expense breakdowns so they don't double-count the parent project
            if granularity_level == "expense_detail":
                return False, None

            pf4c_pillar = "Non-Child"
            secondary_pillar = None
            relevance_tier = "Unrelated"
            child_weight = 0.0
            is_verified = False
            similarity_confidence = 0.0

            active_cats = load_active_pf4c_categories(db)
            scored_pillars = []

            if model and dense_vec is not None:
                pf4c_vecs, active_cats = get_pf4c_vectors(model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, db=db)
                for pillar, p_vec in pf4c_vecs.items():
                    dot_product = np.dot(dense_vec, p_vec)
                    norm1 = np.linalg.norm(dense_vec)
                    norm2 = np.linalg.norm(p_vec)
                    sim = float(dot_product / (norm1 * norm2)) if norm1 > 0 and norm2 > 0 else 0.0
                    # Boost score if explicit Thai keywords from category definition appear in the text
                    cat_keywords = [w.strip() for w in active_cats[pillar][2].split() if len(w.strip()) >= 3 and not w.isascii()]
                    kw_hit = any(kw in thai_text for kw in cat_keywords)
                    scored_pillars.append((sim, kw_hit, pillar))

                scored_pillars.sort(key=lambda x: (x[1], x[0]), reverse=True)
                best_sim, best_kw_hit, best_pillar = scored_pillars[0]
                similarity_confidence = best_sim

                direct_child_keywords = ["เด็ก", "เยาวชน", "นักเรียน", "ทารก", "ปฐมวัย", "กุมาร", "แม่และเด็ก"]
                has_direct_kw = any(k in thai_text for k in direct_child_keywords)

                if best_sim >= 0.52 or best_kw_hit or has_direct_kw:
                    pf4c_pillar = best_pillar
                    relevance_tier = active_cats[pf4c_pillar][0]
                    child_weight = float(active_cats[pf4c_pillar][1])

                    # Check for Multi-Label Secondary Category (must pass strict threshold or keyword match)
                    if len(scored_pillars) > 1:
                        sec_sim, sec_kw_hit, sec_pillar = scored_pillars[1]
                        if sec_sim >= 0.54 or sec_kw_hit:
                            secondary_pillar = sec_pillar
                elif 0.42 <= best_sim < 0.52:
                    pf4c_pillar = "Non-Child"
                    relevance_tier = "Unrelated"
                    child_weight = 0.0
                    pending = PendingReview(
                        document_id=doc_id,
                        page_number=global_page,
                        raw_text=thai_text,
                        extracted_numbers=numbers,
                        reason=f"Borderline Child Relevance ({best_sim:.2f} match to {best_pillar})"
                    )
                    db.add(pending)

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
                secondary_pillar=secondary_pillar,
                relevance_tier=relevance_tier,
                child_weight=child_weight,
                similarity_confidence=similarity_confidence,
                granularity_level=granularity_level,
                is_summary_row=is_summary_row,
                is_verified=is_verified,
                raw_amount=raw_budget_val,
                original_unit=original_unit,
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

    # Skip non-table or zero-budget items instead of storing unrelated text chunks
    return False, None

def save_embeddings_to_db(db, doc_id, extracted_data, start_page, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, budget_year=None, department=None):
    texts_to_embed = [item["thai_text"][:2000] for item in extracted_data]
    for i, item in enumerate(extracted_data):
        item["thai_text"] = texts_to_embed[i]

    if IS_OPENAI:
        batch_size = 100
        dense_vecs = []
        for i in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[i:i + batch_size]
            # Retry with backoff for Free-Tier API rate limits (e.g., OpenRouter 20 RPM)
            for attempt in range(4):
                try:
                    response = openai_client.embeddings.create(input=batch, model=MODEL_NAME)
                    dense_vecs.extend([item.embedding for item in response.data])
                    break
                except Exception as api_err:
                    if attempt < 3:
                        wait_s = 4 * (attempt + 1)
                        print(f"Embedding API rate limit / transient error ({api_err}). Retrying in {wait_s}s...")
                        time.sleep(wait_s)
                    else:
                        raise api_err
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
        global_page = item.get("page_number", start_page)
        vec = dense_vecs[i] if i < len(dense_vecs) else None
        handled, created_item = validate_and_route_item(item, db, doc_id, global_page, budget_year, department, model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME, vec)

        if handled and isinstance(created_item, BudgetLineItem):
            budget_item = BudgetItem(
                document_id=doc_id,
                page_number=global_page,
                bounding_box=item.get("bounding_box"),
                thai_text=item["thai_text"],
                numerical_data=item.get("numerical_data", [])
            )
            db.add(budget_item)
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

def sync_weights_from_categories():
    """Re-evaluates keyword matches and updates relevance_tier and child_weight on non-manually-overridden BudgetLineItems."""
    db = SessionLocal()
    try:
        active_cats = load_active_pf4c_categories(db)
        items = db.query(BudgetLineItem).all()
        for item in items:
            if item.is_verified:
                continue
            text = f"{item.project_name or ''} {item.strategic_plan or ''} {item.enriched_context or ''}"
            matched_pillars = []
            for cat_name, (tier, weight, kw_str) in active_cats.items():
                kws = [w.strip() for w in kw_str.split() if len(w.strip()) >= 3]
                hits = sum(1 for kw in kws if kw in text)
                if hits > 0:
                    matched_pillars.append((hits, cat_name, tier, float(weight)))
            if matched_pillars:
                matched_pillars.sort(key=lambda x: x[0], reverse=True)
                item.pf4c_pillar = matched_pillars[0][1]
                item.relevance_tier = matched_pillars[0][2]
                item.child_weight = matched_pillars[0][3]
                item.secondary_pillar = matched_pillars[1][1] if len(matched_pillars) > 1 else None
            elif item.pf4c_pillar in active_cats:
                tier, weight, _ = active_cats[item.pf4c_pillar]
                item.relevance_tier = tier
                item.child_weight = float(weight)
            else:
                item.pf4c_pillar = "Non-Child"
                item.secondary_pillar = None
                item.relevance_tier = "Unrelated"
                item.child_weight = 0.0
        db.commit()
    finally:
        db.close()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path", type=str)
    parser.add_argument("--year", type=int, default=None)
    parser.add_argument("--department", type=str, default=None)
    parser.add_argument("--type", type=str, default=None)
    parser.add_argument("--chunk_size", type=int, default=25)
    args = parser.parse_args()
    process_file(args.file_path, budget_year=args.year, department=args.department, doc_type=args.type, chunk_size=args.chunk_size)
