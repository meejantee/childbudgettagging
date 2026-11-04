import os
import json
import threading

MANIFEST_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads_cache")
MANIFEST_PATH = os.path.join(MANIFEST_DIR, "checkpoints.json")
_manifest_lock = threading.Lock()

def _ensure_dir():
    os.makedirs(MANIFEST_DIR, exist_ok=True)

def load_manifest() -> dict:
    _ensure_dir()
    with _manifest_lock:
        if not os.path.exists(MANIFEST_PATH):
            return {}
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

def update_checkpoint(filename: str, completed_pages: int, total_pages: int, budget_year: int = None, ministry: str = None, doc_type: str = None, local_path: str = None):
    _ensure_dir()
    with _manifest_lock:
        data = {}
        if os.path.exists(MANIFEST_PATH):
            try:
                with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = {}

        existing = data.get(filename, {})
        data[filename] = {
            "filename": filename,
            "completed_pages": int(completed_pages),
            "total_pages": int(total_pages),
            "budget_year": budget_year if budget_year is not None else existing.get("budget_year"),
            "ministry": ministry if ministry is not None else existing.get("ministry", "Unknown"),
            "doc_type": doc_type if doc_type is not None else existing.get("doc_type", "Annual Budget Plan (เอกสารงบประมาณรายจ่ายประจำปี)"),
            "local_path": local_path if local_path is not None else existing.get("local_path"),
        }

        try:
            with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: could not write manifest checkpoint: {e}")

def remove_checkpoint(filename: str):
    _ensure_dir()
    with _manifest_lock:
        if not os.path.exists(MANIFEST_PATH):
            return
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if filename in data:
                del data[filename]
                with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Warning: could not remove manifest checkpoint for {filename}: {e}")

def get_all_unfinished_checkpoints() -> list[dict]:
    manifest = load_manifest()
    results = []
    for fname, info in manifest.items():
        comp = info.get("completed_pages", 0)
        tot = info.get("total_pages", 0)
        if tot > 0 and comp < tot:
            chunk_sz = 25
            completed_chunks = ((comp - 1) // chunk_sz) + 1 if comp > 0 else 0
            resume_page = (completed_chunks * chunk_sz) + 1
            pct = (comp / tot * 100.0)
            by = info.get("budget_year")
            by_label = f"{by - 543}/{by}" if (by and by > 2400) else (f"{by}/{by + 543}" if by else "Auto-Detect from PDF")
            results.append({
                "filename": fname,
                "local_path": info.get("local_path"),
                "completed_pages": comp,
                "total_pages": tot,
                "resume_page": resume_page,
                "budget_year": by,
                "budget_year_label": by_label,
                "ministry": info.get("ministry", "Unknown"),
                "doc_type": info.get("doc_type", "Annual Budget Plan (เอกสารงบประมาณรายจ่ายประจำปี)"),
                "label": f"{fname} - Saved {comp}/{tot} pages ({pct:.0f}% done -> Resume at Page {resume_page})"
            })
    return results
