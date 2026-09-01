import pdfplumber
import json
import os

class PDFExtractor:
    def __init__(self, tolerance_x=5, tolerance_y=5):
        """
        Initialize the extractor.
        :param tolerance_x: The allowed difference in X coordinates to group elements into the same column.
        :param tolerance_y: The allowed difference in Y coordinates to group elements into the same row.
        """
        self.tolerance_x = tolerance_x
        self.tolerance_y = tolerance_y

    def extract_from_file(self, file_path):
        """
        Extracts structured data from a given PDF file.
        Returns a list of dictionaries, each representing a row of data.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        extracted_data = []

        table_settings = {
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
            "intersection_y_tolerance": 5,
        }

        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                # Try to extract a table using strict line boundaries first
                tables = page.extract_tables(table_settings)

                # Check if we got valid tables
                if tables and any(len(table) > 0 for table in tables):
                    for table in tables:
                        for row in table:
                            # Basic cleanup
                            cleaned_row = [str(cell).strip() if cell else "" for cell in row]
                            # Assuming first column is text and rest are numerical data
                            if cleaned_row and any(cleaned_row):
                                extracted_data.append({
                                    "page_number": page_num,
                                    "thai_text": cleaned_row[0],
                                    "numerical_data": cleaned_row[1:]
                                })
                else:
                    # Fallback to geometric heuristic extraction
                    page_data = self._extract_geometrically(page, page_num)
                    extracted_data.extend(page_data)

        return extracted_data

    def _extract_geometrically(self, page, page_num):
        """
        Uses explicit x/y coordinates of words to cluster them into rows and columns
        when explicit table lines are missing.
        """
        words = page.extract_words()
        if not words:
            return []

        # Sort words top-to-bottom, then left-to-right
        words.sort(key=lambda w: (w['top'], w['x0']))

        rows = []
        current_row = []
        current_y = words[0]['top']

        for word in words:
            # If the vertical difference is within tolerance, it's the same row
            if abs(word['top'] - current_y) <= self.tolerance_y:
                current_row.append(word)
            else:
                # New row
                rows.append(current_row)
                current_row = [word]
                current_y = word['top']

        if current_row:
            rows.append(current_row)

        extracted = []
        for row in rows:
            # Sort words in the row by x0 (left-to-right)
            row.sort(key=lambda w: w['x0'])

            # Simple heuristic: cluster words that are close to each other horizontally
            columns = []
            current_col = []
            current_x = row[0]['x1']

            for word in row:
                if not current_col or (word['x0'] - current_x) <= self.tolerance_x * 2: # Double tolerance for space between words
                     current_col.append(word['text'])
                else:
                    columns.append(" ".join(current_col))
                    current_col = [word['text']]
                current_x = word['x1']

            if current_col:
                columns.append(" ".join(current_col))

            if columns:
                # Assume first big text block is the description, and the rest are numbers (or secondary descriptions)
                text_col = columns[0]
                num_cols = columns[1:] if len(columns) > 1 else []
                extracted.append({
                    "page_number": page_num,
                    "thai_text": text_col,
                    "numerical_data": num_cols
                })

        return self._merge_multiline_descriptions(extracted)

    def _merge_multiline_descriptions(self, rows):
        """
        Attempts to merge wrapped text rows that belong to the same budget item.
        If a row has no numerical data but the previous row does, it might be wrapped text.
        """
        if not rows:
            return []

        merged = []
        current_item = rows[0]

        for next_item in rows[1:]:
            # If the next row has no numbers, assume it is a continuation of the description
            if not next_item['numerical_data'] and current_item['numerical_data']:
                current_item['thai_text'] += " " + next_item['thai_text']
            else:
                merged.append(current_item)
                current_item = next_item

        merged.append(current_item)
        return merged

if __name__ == "__main__":
    # Small test snippet to demonstrate functionality
    # You would point this at an actual PDF file
    print("Extractor initialized.")
