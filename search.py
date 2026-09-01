import os
import numpy as np
from sqlalchemy.orm import joinedload
from models import SessionLocal, BudgetItem, SemanticEmbedding
from pipeline import model # Reuse the loaded model

# Dictionary mapping common English PF4C (Public Finance for Children) terms
# to their formal Thai bureaucratic counterparts.
QUERY_EXPANSION_MAP = {
    "human trafficking": "การค้ามนุษย์",
    "child welfare": "สวัสดิการเด็ก",
    "migrant workers": "แรงงานต่างด้าว",
    "nutrition support": "การสนับสนุนโภชนาการ",
    "early childhood": "เด็กปฐมวัย",
    "education": "การศึกษา",
    "health": "สาธารณสุข",
    "poverty": "ความยากจน",
    "disability": "ความพิการ"
}

def expand_query(query: str) -> str:
    """
    Expands an English query with Thai bureaucratic keywords if matches are found.
    """
    expanded = query
    query_lower = query.lower()
    for eng_term, thai_term in QUERY_EXPANSION_MAP.items():
        if eng_term in query_lower:
            expanded += f" {thai_term}"
    return expanded

def search_budget_items(query: str, top_k: int = 5, min_score: float = 0.0):
    """
    Embeds the user query and searches the database for the most semantically similar budget items
    using pgvector's cosine distance operator (<=>).
    Filters out results that are below the min_score threshold.
    """
    # Pre-process the query for cross-lingual expansion
    expanded_query = expand_query(query)

    if expanded_query != query:
        print(f"Original Query: '{query}'")
        print(f"Expanded Query: '{expanded_query}'")
    else:
        print(f"Searching for: '{query}'")
    db = SessionLocal()

    # 1. Embed the query
    # Pass the EXPANDED query to the embedding model for much higher precision against Thai documents
    query_vector = model.encode(expanded_query).tolist()

    # 2. Retrieve top K items using pgvector cosine distance order
    # Note: pgvector <=> operator computes distance, so we order by distance ascending.
    # The score can be converted back to similarity: similarity = 1 - distance
    results = (
        db.query(SemanticEmbedding)
        .options(joinedload(SemanticEmbedding.budget_item))
        .order_by(SemanticEmbedding.vector.cosine_distance(query_vector))
        .limit(top_k)
        .all()
    )

    if not results:
        print("No results found.")
        db.close()
        return []

    # Calculate similarity score (optional) for the returned results
    formatted_results = []
    for emb in results:
        # Distance = 1 - Cosine Similarity
        # Thus, Cosine Similarity = 1 - Distance
        # We can re-calculate the similarity in python or fetch the distance from the query if needed,
        # but re-calculating here is simple enough to display the score.
        emb_vec = emb.vector
        if emb_vec is not None:
            dot_product = np.dot(query_vector, emb_vec)
            norm1 = np.linalg.norm(query_vector)
            norm2 = np.linalg.norm(emb_vec)
            score = dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
        else:
            score = 0.0

        # Only append if the score meets the minimum threshold
        if score >= min_score:
            formatted_results.append({
                "score": round(score, 4),
                "thai_text": emb.budget_item.thai_text,
                "numerical_data": emb.budget_item.numerical_data,
                "page_number": emb.budget_item.page_number
            })

    db.close()
    return formatted_results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Search the budget database using semantic embeddings.")
    parser.add_argument("query", type=str, help="The search query (in English or Thai)")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to return (default: 5)")
    parser.add_argument("--min_score", type=float, default=0.0, help="Minimum cosine similarity score (0.0 to 1.0) to filter results")

    args = parser.parse_args()

    results = search_budget_items(args.query, top_k=args.top_k, min_score=args.min_score)

    print("\n--- Search Results ---")

    # Also save to a text file for easier reading of Thai fonts on Windows
    output_filename = "search_results.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(f"Search Query: '{args.query}'\n")
        f.write("--- Search Results ---\n")

        for res in results:
            # Print to console
            print(f"\nScore: {res['score']}")
            print(f"Text: {res['thai_text']}")
            print(f"Numbers: {res['numerical_data']}")
            print(f"Page: {res['page_number']}")

            # Write to file
            f.write(f"\nScore: {res['score']}\n")
            f.write(f"Text: {res['thai_text']}\n")
            f.write(f"Numbers: {res['numerical_data']}\n")
            f.write(f"Page: {res['page_number']}\n")

    print(f"\n[!] Results have also been saved to {output_filename} for easier reading.")
