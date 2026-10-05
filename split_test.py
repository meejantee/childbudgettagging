import re

def smart_split_cell(x):
    if not isinstance(x, str):
        return x
    val = x.strip()
    if val == "-":
        return x

    # 1. Real newlines
    if '\n' in val:
        return [v.strip() for v in val.split('\n')]

    # 2. Dashes serving as bullets
    bullet_pattern = r'(?:^|\s)-\s+'
    parts = re.split(bullet_pattern, val)
    clean_parts = [p.strip() for p in parts if p.strip()]
    if len(clean_parts) > 1 and len(re.findall(bullet_pattern, val)) > 1:
        return ["- " + p for p in clean_parts]

    # 3. Repeated words (e.g., "ร้อยละ ร้อยละ")
    words = val.split()
    if len(words) == 2 and words[0] == words[1]:
        return [words[0], words[1]]

    # 4. Spaced numbers/dashes (e.g., "90 -", "90 60", "88.50 88.50", "- 4")
    # A pattern that matches strings consisting ONLY of numbers and dashes separated by spaces
    num_dash_spaced = r'^([\d\.\-]+\s+)+[\d\.\-]+$'
    if re.match(num_dash_spaced, val):
        return [v for v in val.split(' ') if v]

    return x

test_cases = [
    "90 -",
    "90 60",
    "- 4",
    "88.50",
    "ร้อยละ ร้อยละ",
    "ร้อยละ",
    "ตัวชี้วัด: 1\nตัวชี้วัด: 2",
    "just normal text",
    "- item 1 - item 2"
]

for t in test_cases:
    print(f"{repr(t)} -> {repr(smart_split_cell(t))}")
