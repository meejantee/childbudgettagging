# Multi-Agent Development Protocol (`MULTI_AGENT.md`)

> Coordination rules for running **Builder**, **Reviewer (QA/PF4C)**, and **Design Explorer** agents on the UNICEF Thailand Child Budget Tagging & PF4C repository.  
> **Single Source of Truth:** All agents MUST read and follow [`AGENTS.md`](AGENTS.md) for database schema, PF4C tagging methodology, Thai orthography rules, and UI conventions.

---

## 1. The 3 Roles

| Role | Role File | Workspace Mode | Write Access? | Purpose |
|---|---|---|---|---|
| **1. Main Builder** | [`.agents/roles/builder.md`](.agents/roles/builder.md) | `inherit` (main workspace) | **Yes** (code + DB) | Implements features, bug fixes, PF4C rules, and DB updates. |
| **2. QA & PF4C Reviewer** | [`.agents/roles/reviewer.md`](.agents/roles/reviewer.md) | `inherit` (read-only checks) | **No** (audit only) | Verifies Builder's diff, syntax, DB totals, and PF4C accuracy. |
| **3. Design Explorer** | [`.agents/roles/design-explorer.md`](.agents/roles/design-explorer.md) | `branch` or `share` (isolated) | **Isolated branch only** | Proposes alternative UI layouts, visualizations, or architecture options. |

---

## 2. Standard Workflows

### Workflow A: Maker-Checker (Builder → Reviewer)
1. **Builder** implements the requested change in the main workspace (`app.py`, `pipeline.py`, etc.) and runs initial syntax/smoke checks.
2. **Reviewer** inspects `git diff`, runs `py_compile`, audits PostgreSQL totals/PF4C classifications, and returns a **PASS** or **CHANGES REQUESTED** report with exact file/line references.
3. **Builder** fixes any issues flagged by Reviewer. Reviewer **never** silently edits Builder's files in the main workspace.

### Workflow B: Main + Design Diversifier (Builder + Design Explorer)
1. **Main Builder** keeps `main` stable and runnable.
2. **Design Explorer** works in an **isolated workspace** (`branch` or `share`, or a separate prototype file) to explore 2–3 distinct UI/UX or architectural alternatives without touching `main`.
3. The user compares the options and picks a direction; **Main Builder** merges or implements the chosen design cleanly into `main`.

---

## 3. Shared Safety & Concurrency Rules

1. **One Writer on Main & PostgreSQL:** Only the **Builder** writes to tracked files in `main` or mutates rows in `childbudgettagging-db-1`. Reviewer and Design Explorer must treat the live PostgreSQL database as **read-only**.
2. **Windows UTF-8 Rule:** Any agent running Python commands that print Thai text (`฿`, Thai script) must set `$env:PYTHONIOENCODING="utf-8"` (PowerShell) or write UTF-8 bytes.
3. **Never Commit Secrets or Large Local Caches:** Never stage `.env` or untracked PDFs in `uploads_cache/`.
4. **Handoff Format:** Every agent's final report to the coordinator/user must state:
   - Exact files read/modified (with line numbers)
   - Commands run and observed results (no guessed counts or timings)
   - Open risks or blockers, if any
