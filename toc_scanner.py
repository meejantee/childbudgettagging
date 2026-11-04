import os
import re
import datetime
from pypdf import PdfReader
from pythainlp.util import normalize as thai_normalize
from models import SessionLocal, BudgetLineItem


def normalize_fiscal_year(year: int = None) -> int:
    if year and year > 0:
        return year + 543 if year < 2400 else year
    return None


def detect_fiscal_year_from_text(text: str, filename: str = "") -> int:
    thai_to_arabic = str.maketrans('๐๑๒๓๔๕๖๗๘๙', '0123456789')
    text = (text or "").translate(thai_to_arabic)
    filename = (filename or "").translate(thai_to_arabic)
    combined_text = filename + " " + text
    explicit_match = re.search(r'(?:ปีงบประมาณ|พ\.ศ\.|ปี|FY|Fiscal\s*Year)\s*(?:พ\.ศ\.)?\s*(25[5-9]\d|20[1-4]\d)', combined_text)
    if explicit_match:
        return normalize_fiscal_year(int(explicit_match.group(1)))
    standalone_match = re.search(r'\b(25[6-8]\d)\b', combined_text)
    if standalone_match:
        return normalize_fiscal_year(int(standalone_match.group(1)))
    return datetime.date.today().year + 543


def _clean_toc_entity_name(raw_name: str) -> str:
    """Cleans up font-corrupted Thai TOC entity names and maps to official canonical agency names."""
    s = (raw_name or "").replace('\ufffd', '')
    s = re.sub(r'[\u0000-\u001f\u007f-\u009f\ufffd]', '', s)
    s = re.sub(r'[\u0e30-\u0e3a\u0e47-\u0e4e]{2,}', lambda m: m.group(0)[0], s)
    s = thai_normalize(s)
    fixes = {
        "สำานักงาน": "สำนักงาน",
        "สํานักงาน": "สำนักงาน",
        "สำาำนักั งานั": "สำนักงาน",
        "สำาำนักังานั": "สำนักงาน",
        "สำ นักั งานั": "สำนักงาน",
        "สำนักังานั": "สำนักงาน",
        "สำนัักงนั": "สำนักงาน",
        "สำถึาบนัั": "สถาบัน",
        "สำถึบันั": "สถาบัน",
        "ปลัดั": "ปลัด",
        "ปลััด": "ปลัด",
        "คลังั": "คลัง",
        "คลััง": "คลัง",
        "กรมธนัารกั ษ์์": "กรมธนารักษ์",
        "กรมธนัรกั ษ์": "กรมธนารักษ์",
        "กรมบญั ชีีกลัาง": "กรมบัญชีกลาง",
        "กรมบญั ชีกลัง": "กรมบัญชีกลาง",
        "กรมศุลัุ กากร": "กรมศุลกากร",
        "กรมศุลั กากร": "กรมศุลกากร",
        "กรมสำรรพสำามิต": "กรมสรรพสามิต",
        "กรมสำรรพสำมิต": "กรมสรรพสามิต",
        "กรมสำรรพากร": "กรมสรรพากร",
        "รฐั วสำิ าหกจิ": "รัฐวิสาหกิจ",
        "รฐั วสำ าหกจิ": "รัฐวิสาหกิจ",
        "หนัีสำาธารณะ": "หนี้สาธารณะ",
        "หนัีสำธารณะ": "หนี้สาธารณะ",
        "เศุรษ์ฐกจิ": "เศรษฐกิจ",
        "เศร่ษฐกิจ": "เศรษฐกิจ",
        "ต่งประเทศุ": "ต่างประเทศ",
        "ต่างประเทศุ": "ต่างประเทศ",
        "ท่องเท่ยว": "ท่องเที่ยว",
        "แลัะกฬี า": "และกีฬา",
        "แลักฬี า": "และกีฬา",
        "กรมพลัศุึกษ์า": "กรมพลศึกษา",
        "กรมพลัศุกษ์": "กรมพลศึกษา",
        "มหาวทิ ยาลัยั": "มหาวิทยาลัย",
        "การกฬี า": "การกีฬา",
        "ชีาติ": "ชาติ",
        "ชีติ": "ชาติ",
        "พฒั นัาสำงั คม": "พัฒนาสังคม",
        "พฒั นัสำงั คม": "พัฒนาสังคม",
        "ความมนัั คง": "ความมั่นคง",
        "มนัุษ์ย์": "มนุษย์",
        "มนัษ์ย์": "มนุษย์",
        "กรมกจิ การเด็กแลัะเยาวชีนั": "กรมกิจการเด็กและเยาวชน",
        "กรมกจิ การเด็กแลัเยาวชีนั": "กรมกิจการเด็กและเยาวชน",
        "กรมกจิ การผู้้สำ้ ้งอายุ": "กรมกิจการผู้สูงอายุ",
        "กรมกจิ การผูสำ ้งอายุ": "กรมกิจการผู้สูงอายุ",
        "สำตรแี ลัะสำถึาบนัั ครอบครวั": "สตรีและสถาบันครอบครัว",
        "สำตรแี ลัสำถึบนั ครอบครวั": "สตรีและสถาบันครอบครัว",
        "สำวสำั ดิการ": "สวัสดิการ",
        "สำวสำ ดิการ": "สวัสดิการ",
        "คนัพกิ าร": "คนพิการ",
        "องคก์ รชีมุ ชีนั": "องค์กรชุมชน",
        "บัรรเทา": "บรรเทา",
        "สาธารณภััย": "สาธารณภัย",
        "พััฒนา": "พัฒนา",
        "ทั้องถิ่น": "ท้องถิ่น",
        "รััฐ": "รัฐ",
        "มนัตรี": "มนตรี",
    }
    for k, v in fixes.items():
        s = s.replace(k, v)
    s = re.sub(r'ส\s*านักงาน', 'สำนักงาน', s)
    s = re.sub(r'[\u0e30-\u0e3a\u0e47-\u0e4e]{2,}', lambda m: m.group(0)[0], s)
    s = re.sub(r'\s+', ' ', s).strip()

    # Priority canonical regex mappings (specific departments first, then general ministries)
    canonical = [
        # Departments - Foreign Affairs
        (r'ปลัด.*ต.*งประเทศ', "สำนักงานปลัดกระทรวงการต่างประเทศ"),
        
        # Departments - Finance
        (r'ปลัด.*คลัง', "สำนักงานปลัดกระทรวงการคลัง"),
        (r'ธนารักษ์|ธนั.*รก', "กรมธนารักษ์"),
        (r'บัญชีกลาง|บญั.*ชี', "กรมบัญชีกลาง"),
        (r'ศุลกากร|ศุลั.*กากร', "กรมศุลกากร"),
        (r'สรรพสามิต', "กรมสรรพสามิต"),
        (r'สรรพากร', "กรมสรรพากร"),
        (r'นโยบายรัฐวิสาหกิจ|รฐั.*ว.*สาหกิจ', "สำนักงานคณะกรรมการนโยบายรัฐวิสาหกิจ"),
        (r'บริหารหนี.*สาธารณะ|บริหารหนี้', "สำนักงานบริหารหนี้สาธารณะ"),
        (r'เศรษฐกิจการคลัง|เศุรษ์ฐกจิ.*คลัง', "สำนักงานเศรษฐกิจการคลัง"),
        (r'เพื่อนบ้าน|เพั.*อนับ', "สำนักงานความร่วมมือพัฒนาเศรษฐกิจกับประเทศเพื่อนบ้าน (องค์การมหาชน)"),
        
        # Departments - Tourism & Sports
        (r'ปลัด.*ท่องเท', "สำนักงานปลัดกระทรวงการท่องเที่ยวและกีฬา"),
        (r'กรมการท่องเท', "กรมการท่องเที่ยว"),
        (r'พลศึกษา|พลัศุ', "กรมพลศึกษา"),
        (r'มหาวิทยาลัย.*กีฬา', "มหาวิทยาลัยการกีฬาแห่งชาติ"),
        (r'องค์.*ริหาร|องค์.*บริหาร|พื้นที่พิเศษ|อย.*งย.*งยน|อย่งยง|องค.*บ.*ร.*ห.*ร', "องค์การบริหารการพัฒนาพื้นที่พิเศษเพื่อการท่องเที่ยวอย่างยั่งยืน (องค์การมหาชน)"),
        
        # Departments - MSDHS
        (r'ปลัด.*พัฒนาสังคม|ปลัด.*มนุษย์|ปลัด.*มน.*คง', "สำนักงานปลัดกระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์"),
        (r'เด็กแล.*เยาว|เด็กและเยาวชน', "กรมกิจการเด็กและเยาวชน"),
        (r'ผู.*งอายุ|ผู้สูงอายุ|ผ.*สำ.*งอายุ', "กรมกิจการผู้สูงอายุ"),
        (r'กจิ.*สตรี|สตรี.*ครอบครัว|ครอบครวั', "กรมกิจการสตรีและสถาบันครอบครัว"),
        (r'พัฒนาสังคม.*สวัสดิการ|สวัสดิการ', "กรมพัฒนาสังคมและสวัสดิการ"),
        (r'สำ.*ง.*เสำ.*รมิ|ส่งเสริม.*คนพิการ|คุณภาพชีวิตคนพิการ|คนพิการ|คนัพกิ าร', "กรมส่งเสริมและพัฒนาคุณภาพชีวิตคนพิการ"),
        (r'สำถึ.*บนั.*พฒั.*นั|องค์กรชุมชน|องคก์ รชีมุ ชีนั', "สถาบันพัฒนาองค์กรชุมชน (องค์การมหาชน)"),
        
        # Departments - Interior (MOI)
        (r'ปลัด.*มหาดไทย', "สำนักงานปลัดกระทรวงมหาดไทย"),
        (r'การปกครอง\b', "กรมการปกครอง"),
        (r'พัฒนาชุมชน', "กรมการพัฒนาชุมชน"),
        (r'กรมท.*ดิน', "กรมที่ดิน"),
        (r'ป้องกันและบรรเทาสาธารณภัย', "กรมป้องกันและบรรเทาสาธารณภัย"),
        (r'โยธาธิการและผังเมือง', "กรมโยธาธิการและผังเมือง"),
        (r'ท้องถิ่น|ท้องถิน', "กรมส่งเสริมการปกครองท้องถิ่น"),

        # Ministries & Top-Level State Organs (broader matches)
        (r'สำนักนายก', "สำนักนายกรัฐมนตรี"),
        (r'ไม่สังกัดสำนักนายก|ส่วนราชการไม่สังกัด', "ส่วนราชการไม่สังกัดสำนักนายกรัฐมนตรี"),
        (r'หน่วยงานของรัฐสภา|รัฐสภา\b', "หน่วยงานของรัฐสภา"),
        (r'หน่วยงานของศาล|ศาลยุติธรรม|ศาลปกครอง|ศาลรัฐธรรมนูญ', "หน่วยงานของศาล"),
        (r'องค์กรอิสระ', "หน่วยงานขององค์กรอิสระตามรัฐธรรมนูญ"),
        (r'องค์กรอัยการ|อัยการสูงสุด', "หน่วยงานขององค์กรอัยการ"),
        (r'องค์กรปกครองส่วนท้องถิ่น|ส่วนท้องถิ่น', "องค์กรปกครองส่วนท้องถิ่น"),
        (r'รัฐวิสาหกิจ\b', "รัฐวิสาหกิจ"),
        (r'ทุนหมุนเวียน|เงินทุนหมุนเวียน', "ทุนหมุนเวียน"),
        (r'การอุดมศึกษา|อว\b', "กระทรวงการอุดมศึกษา วิทยาศาสตร์ วิจัยและนวัตกรรม"),
        (r'ดิจิทัลเพื่อเศรษฐกิจและสังคม|ดีอี\b', "กระทรวงดิจิทัลเพื่อเศรษฐกิจและสังคม"),
        (r'ทรัพยากรธรรมชาติและสิ่งแวดล้อม', "กระทรวงทรัพยากรธรรมชาติและสิ่งแวดล้อม"),
        (r'พลังงาน\b', "กระทรวงพลังงาน"),
        (r'พาณิชย์\b', "กระทรวงพาณิชย์"),
        (r'วัฒนธรรม\b', "กระทรวงวัฒนธรรม"),
        (r'อุตสาหกรรม\b', "กระทรวงอุตสาหกรรม"),
        (r'กลาโหม\b', "กระทรวงกลาโหม"),
        (r'ท่องเท.*ก่ฬ|ท่องเท.*กีฬา', "กระทรวงการท่องเที่ยวและกีฬา"),
        (r'ต.*งประเทศ', "กระทรวงการต่างประเทศ"),
        (r'พัฒนาสังคม.*มนุษย์|ความมน.*คงของมนุษย์|ความมั่นคงของมนุษย์', "กระทรวงการพัฒนาสังคมและความมั่นคงของมนุษย์"),
        (r'การคลัง', "กระทรวงการคลัง"),
        (r'มหาดไทย', "กระทรวงมหาดไทย"),
        (r'เกษตร.*สหกรณ์', "กระทรวงเกษตรและสหกรณ์"),
        (r'คมนาคม', "กระทรวงคมนาคม"),
        (r'ศึกษาธิการ', "กระทรวงศึกษาธิการ"),
        (r'สาธารณสุข', "กระทรวงสาธารณสุข"),
        (r'ยุติธรรม', "กระทรวงยุติธรรม"),
        (r'แรงงาน', "กระทรวงแรงงาน"),
    ]

    for pattern, clean_val in canonical:
        if re.search(pattern, s):
            return clean_val

    return s


THAI_DIGITS_MAP = str.maketrans('๐๑๒๓๔๕๖๗๘๙', '0123456789')


def normalize_toc_text(text: str) -> str:
    """Normalizes Thai digits and font vowel anomalies in Table of Contents."""
    if not text:
        return ""
    # 1. Convert Thai numerals (๑, ๒, ๓...) to standard Arabic digits (1, 2, 3...)
    t = text.translate(THAI_DIGITS_MAP)
    # 2. Normalize corrupted font variants of 'ถึง' (e.g. 'ถึึง', 'ถึงึ')
    t = re.sub(r'ถ[\u0e30-\u0e3a\u0e47-\u0e4e]*ง[\u0e30-\u0e3a\u0e47-\u0e4e]*', 'ถึง', t)
    # 3. Collapse multiple identical combining Thai vowel marks
    t = re.sub(r'[\u0e30-\u0e3a\u0e47-\u0e4e]{2,}', lambda m: m.group(0)[0], t)
    return t


def has_valid_toc_page_range(text: str) -> bool:
    """Returns True if text contains a valid book page range (excluding fiscal year ranges >= 2000)."""
    for m in re.finditer(r'\b(\d{1,4})\s*ถึง\s*(\d{1,4})\b', text):
        if int(m.group(1)) < 2000 and int(m.group(2)) < 2000 and int(m.group(1)) <= int(m.group(2)):
            return True
    return False


def stitch_multiline_toc(text: str) -> str:
    """Joins long agency names in the TOC that wrap into a second line before the page numbers."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    stitched = []
    i = 0
    while i < len(lines):
        line = lines[i]
        has_range = bool(re.search(r'\d+\s*ถึง\s*\d+', line))
        if not has_range and i + 1 < len(lines):
            next_line = lines[i + 1]
            next_has_range = bool(re.search(r'\d+\s*ถึง\s*\d+', next_line))
            next_is_new_entry = bool(re.match(r'^(?:\(\d+\)|กระทรวง|สำนักนายก|หน่วยงาน|ส่วนราชการ|รัฐวิสาหกิจ|ศาล|รัฐสภา|องค์กร)', next_line))
            if next_has_range and not next_is_new_entry:
                stitched.append(f"{line} {next_line}")
                i += 2
                continue
        stitched.append(line)
        i += 1
    return "\n".join(stitched)


def scan_pdf_toc_structure(file_path: str) -> dict:
    """
    Fast Table of Contents (สารบัญ) & Topline Ceiling scanner.
    Reliably detects all Ministries and indented (1), (2) Departments across multi-hundred-page Thai budget books,
    maps Book Pages -> PDF Pages (handling front-matter offset), and checks PostgreSQL for completion status.
    """
    import pdfplumber

    if not file_path or not os.path.exists(file_path) or not file_path.lower().endswith(".pdf"):
        return {"has_toc": False, "total_pages": 1, "fiscal_year": datetime.date.today().year + 543, "offset": 0, "ministries": []}

    cover_texts = []
    toc_pages = []
    total_pages = 1

    try:
        with pdfplumber.open(file_path) as pdf:
            total_pages = len(pdf.pages)
            scan_limit = min(35, total_pages)
            for idx in range(scan_limit):
                raw = pdf.pages[idx].extract_text() or ""
                if idx < 12:
                    cover_texts.append(raw)
                txt_norm = normalize_toc_text(raw)
                if has_valid_toc_page_range(txt_norm) and any(k in txt_norm for k in ('วิสัย', 'พันธกิจ', 'สารบัญ', 'สำารบัญ', 'งบประมาณ', 'หนัา้', 'หน้า')):
                    toc_pages.append((idx + 1, txt_norm))
    except Exception:
        pass

    if not toc_pages:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        scan_limit = min(35, total_pages)
        for idx in range(scan_limit):
            raw = reader.pages[idx].extract_text() or ""
            if idx < 12:
                cover_texts.append(raw)
            txt_norm = normalize_toc_text(raw)
            if has_valid_toc_page_range(txt_norm):
                toc_pages.append((idx + 1, txt_norm))

    fiscal_year = detect_fiscal_year_from_text("\n".join(cover_texts), os.path.basename(file_path))

    if not toc_pages:
        return {
            "has_toc": False,
            "total_pages": total_pages,
            "fiscal_year": fiscal_year,
            "offset": 0,
            "ministries": []
        }

    offset = toc_pages[-1][0]
    full_toc = stitch_multiline_toc("\n".join(t for _, t in toc_pages))

    # Parse all Ministry (dept_no=None) and Department (dept_no='1','2',...) headers in the TOC
    pattern = re.compile(r'(?:\((\d+)\)\s*)?([^\n\d]+?)\s+(\d{1,4})\s*ถึง\s*(\d{1,4})')
    raw_matches = list(pattern.finditer(full_toc))
    matches = [m for m in raw_matches if int(m.group(3)) < 2000 and int(m.group(4)) < 2000 and int(m.group(3)) <= int(m.group(4))]
    if not matches:
        return {
            "has_toc": False,
            "total_pages": total_pages,
            "fiscal_year": fiscal_year,
            "offset": offset,
            "ministries": []
        }

    # Calibrate exact offset using the first entry's book start page
    first_b_start = int(matches[0].group(3))
    reader = PdfReader(file_path)
    for delta in [0, 1, -1, 2, -2]:
        cand_pdf = first_b_start + offset + delta
        if 1 <= cand_pdf <= total_pages:
            cand_txt = reader.pages[cand_pdf - 1].extract_text() or ""
            if any(k in cand_txt for k in ("วิสัยทัศน์", "พันธกิจ", "งบประมาณรายจ่าย", "งบประมาณ")):
                offset = offset + delta
                break

    ministries = []
    current_ministry = None

    for i, m in enumerate(matches):
        dept_no = m.group(1)
        raw_name = _clean_toc_entity_name(m.group(2))
        b_start = int(m.group(3))
        b_end = int(m.group(4))
        pdf_start = max(1, min(total_pages, b_start + offset))
        pdf_end = max(pdf_start, min(total_pages, b_end + offset))

        # Inspect the TOC block between this header and the next header to find Section 6 & Section 7 book pages
        block_start = m.end()
        block_end = matches[i + 1].start() if i + 1 < len(matches) else len(full_toc)
        block_txt = full_toc[block_start:block_end]

        sec_pages = {}
        for sec_m in re.finditer(r'([1-8])\.\s*[^\d]+?(?:25\d\d[^\d]*?(?:-\s*25\d\d[^\d]*?)?)?\s+(\d+)', block_txt):
            s_no = int(sec_m.group(1))
            s_page = int(sec_m.group(2))
            if b_start <= s_page <= b_end and s_no not in sec_pages:
                sec_pages[s_no] = s_page

        sec6_book = sec_pages.get(6, b_start + 4)
        sec7_book = sec_pages.get(7, sec6_book + 2)

        # Read topline page for 10+ digit Baht ceiling
        topline_ceiling_m = 0.0
        if 1 <= pdf_start <= total_pages:
            top_txt = reader.pages[pdf_start - 1].extract_text() or ""
            big_nums = [
                float(n.replace(",", ""))
                for n in re.findall(r'\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?', top_txt)
                if float(n.replace(",", "")) >= 10_000_000
            ]
            if len(big_nums) >= 2:
                topline_ceiling_m = round(big_nums[1] / 1_000_000.0, 4)
            elif len(big_nums) == 1:
                topline_ceiling_m = round(big_nums[0] / 1_000_000.0, 4)

        if dept_no is None:
            min_sec6_pdf = max(1, min(total_pages, sec6_book + offset))
            dept_ceilings_from_min_sec6 = {}
            dept_clean_names_from_min_sec6 = {}
            min_ceiling_m = topline_ceiling_m

            # Parse Ministry Section 6.2 (จำแนกตามหน่วยงาน) which lists exact clean names + ceilings for all departments
            for p_idx in range(min_sec6_pdf, min(total_pages + 1, min_sec6_pdf + 4)):
                s6_txt = thai_normalize(reader.pages[p_idx - 1].extract_text() or "")
                tot_m = re.search(r'รวมทั้งสิ้น\s+(\d{1,3}(?:,\d{3})*\.\d+)', s6_txt)
                if tot_m and min_ceiling_m <= 100.0:
                    min_ceiling_m = float(tot_m.group(1).replace(",", ""))
                for dm in re.finditer(r'(?:^|\n)\s*(\d+)\.\s*([^\d\n]+?)\s+(\d{1,3}(?:,\d{3})*\.\d+)', s6_txt):
                    d_idx = dm.group(1).strip()
                    d_clean_name = _clean_toc_entity_name(dm.group(2).strip())
                    d_val_m = float(dm.group(3).replace(",", ""))
                    dept_ceilings_from_min_sec6[d_idx] = d_val_m
                    dept_clean_names_from_min_sec6[d_idx] = d_clean_name

            min_overview_end_book = b_end
            if i + 1 < len(matches) and matches[i + 1].group(1) is not None:
                min_overview_end_book = int(matches[i + 1].group(3)) - 1
            min_overview_end_pdf = max(pdf_start, min(total_pages, min_overview_end_book + offset))

            current_ministry = {
                "ministry_name": _clean_toc_entity_name(raw_name),
                "book_start": b_start,
                "book_end": b_end,
                "pdf_start": pdf_start,
                "pdf_end": pdf_end,
                "overview_pdf_start": pdf_start,
                "overview_pdf_end": min_overview_end_pdf,
                "official_ceiling_m": min_ceiling_m,
                "_dept_ceilings_map": dept_ceilings_from_min_sec6,
                "_dept_names_map": dept_clean_names_from_min_sec6,
                "departments": []
            }
            ministries.append(current_ministry)
        else:
            if current_ministry is None:
                current_ministry = {
                    "ministry_name": "กระทรวง (Auto-Detected)",
                    "book_start": b_start,
                    "book_end": b_end,
                    "pdf_start": pdf_start,
                    "pdf_end": pdf_end,
                    "overview_pdf_start": pdf_start,
                    "overview_pdf_end": pdf_start,
                    "official_ceiling_m": 0.0,
                    "_dept_ceilings_map": {},
                    "_dept_names_map": {},
                    "departments": []
                }
                ministries.append(current_ministry)

            clean_dname = current_ministry["_dept_names_map"].get(dept_no) or _clean_toc_entity_name(raw_name)
            d_ceiling_m = current_ministry["_dept_ceilings_map"].get(dept_no) or topline_ceiling_m

            sec6_pdf = max(pdf_start, min(pdf_end, sec6_book + offset))
            sec7_pdf = max(sec6_pdf, min(pdf_end, sec7_book + offset))
            if d_ceiling_m <= 0 and 1 <= sec6_pdf <= total_pages:
                s6_d_txt = reader.pages[sec6_pdf - 1].extract_text() or ""
                d_big = [
                    float(n.replace(",", ""))
                    for n in re.findall(r'\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?', s6_d_txt)
                    if float(n.replace(",", "")) >= 1_000_000
                ]
                if d_big:
                    d_ceiling_m = round(d_big[0] / 1_000_000.0, 4)

            current_ministry["departments"].append({
                "dept_no": dept_no,
                "dept_name": f"({dept_no}) {clean_dname}",
                "clean_name": clean_dname,
                "ministry_name": current_ministry["ministry_name"],
                "book_start": b_start,
                "book_end": b_end,
                "pdf_start": pdf_start,
                "pdf_end": pdf_end,
                "sec6_pdf": sec6_pdf,
                "sec7_pdf": sec7_pdf,
                "official_ceiling_m": d_ceiling_m,
                "status": "new",
                "already_in_db": False,
                "db_rows": 0,
                "db_budget_m": 0.0,
            })

    db = SessionLocal()
    try:
        existing_items = db.query(BudgetLineItem).filter(BudgetLineItem.fiscal_year == fiscal_year).all()
        for m_obj in ministries:
            m_obj.pop("_dept_ceilings_map", None)
            m_obj.pop("_dept_names_map", None)
            if m_obj["departments"]:
                dept_sum = round(sum(d["official_ceiling_m"] for d in m_obj["departments"]), 4)
                if dept_sum > m_obj["official_ceiling_m"]:
                    m_obj["official_ceiling_m"] = dept_sum

            for d_obj in m_obj["departments"]:
                d_tag = d_obj["dept_name"]
                d_clean = d_obj["clean_name"]
                p_s, p_e = d_obj["pdf_start"], d_obj["pdf_end"]
                matched_rows = [
                    it for it in existing_items
                    if (
                        d_tag in (it.hierarchy_breadcrumb or "")
                        or (m_obj["ministry_name"] in (it.ministry or "") and p_s <= (it.page_number or 0) <= p_e)
                    )
                ]
                if matched_rows:
                    min_p = min((it.page_number or p_s) for it in matched_rows)
                    max_p = max((it.page_number or p_s) for it in matched_rows)
                    d_obj["db_rows"] = len(matched_rows)
                    d_obj["db_budget_m"] = round(sum(float(it.budget_amount or 0) / 1e6 for it in matched_rows), 2)
                    d_obj["db_min_page"] = min_p
                    d_obj["db_max_page"] = max_p

                    # A department is fully completed if its max scanned page reached near pdf_end
                    if max_p >= p_e - 3:
                        d_obj["already_in_db"] = True
                        d_obj["status"] = "completed"
                    else:
                        d_obj["already_in_db"] = False
                        d_obj["status"] = "unfinished"
                        d_obj["resume_page"] = max_p + 1
                else:
                    d_obj["status"] = "new"
                    d_obj["already_in_db"] = False
    except Exception:
        pass
    finally:
        db.close()

    return {
        "has_toc": True,
        "total_pages": total_pages,
        "fiscal_year": fiscal_year,
        "offset": offset,
        "ministries": ministries
    }
