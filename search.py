import os
import numpy as np
from sqlalchemy.orm import joinedload
from models import SessionLocal, BudgetItem, SemanticEmbedding
from pipeline import get_model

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
    expanded = query
    query_lower = query.lower()
    for eng_term, thai_term in QUERY_EXPANSION_MAP.items():
        if eng_term in query_lower:
            expanded += f" {thai_term}"
    return expanded

import streamlit as st

@st.cache_resource
def get_cached_model(model_name: str):
    """Caches the heavy embedding model to prevent reloading on every search query."""
    return get_model()

def search_budget_items(query: str, top_k: int = 5, min_score: float = 0.0):
    # Retrieve current env model
    current_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

    # Load model using Streamlit cache so we don't reload multi-GB files on every query
    model, IS_BGE, IS_OPENAI, openai_client, MODEL_NAME = get_cached_model(current_model)

    expanded_query = expand_query(query)

    if expanded_query != query:
        print(f"Original Query: '{query}'")
        print(f"Expanded Query: '{expanded_query}'")
    else:
        print(f"Searching for: '{query}'")

    db = SessionLocal()

    # Generate dense and/or sparse representations of the query
    if IS_OPENAI:
        if not openai_client:
            raise ValueError("OpenAI client not initialized. Check API Key.")
        response = openai_client.embeddings.create(input=[expanded_query], model=MODEL_NAME)
        query_dense = response.data[0].embedding
        query_sparse = {}
    elif IS_BGE:
        embeddings = model.encode([expanded_query], return_dense=True, return_sparse=True)
        query_dense = embeddings['dense_vecs'][0].tolist()
        query_sparse = embeddings['lexical_weights'][0] # Used later for hybrid search algorithms
    else:
        query_dense = model.encode(expanded_query).tolist()
        query_sparse = {}

    # Retrieve top K items using pgvector cosine distance on the DENSE vector
    results = (
        db.query(SemanticEmbedding)
        .options(joinedload(SemanticEmbedding.budget_line_item))
        .filter(SemanticEmbedding.budget_line_item_id != None)
        .order_by(SemanticEmbedding.vector.cosine_distance(query_dense))
        .limit(top_k)
        .all()
    )

    if not results:
        print("No results found.")
        db.close()
        return []

    formatted_results = []
    for emb in results:
        emb_vec = emb.vector
        if emb_vec is not None:
            dot_product = np.dot(query_dense, emb_vec)
            norm1 = np.linalg.norm(query_dense)
            norm2 = np.linalg.norm(emb_vec)
            score = dot_product / (norm1 * norm2) if norm1 > 0 and norm2 > 0 else 0.0
        else:
            score = 0.0

        if score >= min_score and emb.budget_line_item:
            line_item = emb.budget_line_item

            structured_data = [{
                "National Strategy": line_item.national_strategy,
                "Master Plan": line_item.master_plan,
                "Strategic Plan": line_item.strategic_plan,
                "Project Plan": line_item.project_plan,
                "Amount": line_item.budget_amount,
                "Ministry": line_item.ministry,
                "Year": line_item.fiscal_year
            }]

            formatted_results.append({
                "dense_score": round(score, 4),
                "thai_text": line_item.enriched_context,
                "sparse_weights_sample": dict(list((emb.sparse_weights or {}).items())[:5]),
                "page_number": line_item.page_number,
                "bounding_box": None, # Removed for structured lines, could add back if needed
                "structured_data": structured_data
            })

    db.close()
    return formatted_results

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Verify budget extraction via Dense Vector search.")
    parser.add_argument("query", type=str, help="The search query")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to return")
    parser.add_argument("--min_score", type=float, default=0.0, help="Minimum dense cosine similarity score")

    args = parser.parse_args()

    results = search_budget_items(args.query, top_k=args.top_k, min_score=args.min_score)

    print("\n--- Search & Verification Results ---")

    output_filename = "search_results.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write(f"Search Query: '{args.query}'\n")
        f.write("--- Search Results ---\n")

        for res in results:
            # Print to console
            print(f"\nDense Score: {res['dense_score']}")
            print(f"Text: {res['thai_text']}")
            print(f"Page: {res['page_number']}")
            print(f"BBox: {res['bounding_box']}")
            print(f"Sparse Metadata: {res['sparse_weights_sample']}")

            # Write to file
            f.write(f"\nDense Score: {res['dense_score']}\n")
            f.write(f"Text: {res['thai_text']}\n")
            f.write(f"Page: {res['page_number']}\n")
            f.write(f"BBox: {res['bounding_box']}\n")
            f.write(f"Sparse Metadata: {res['sparse_weights_sample']}\n")

    print(f"\n[!] Verification results saved to {output_filename}")

def explain_match(query: str, matched_text: str) -> str:
    """Uses the configured Frontier Chat Model to explain why a search result matched the query."""
    import os
    from openai import OpenAI

    chat_model = os.getenv("CHAT_MODEL_NAME", "gpt-4o-mini")
    chat_base_url = os.getenv("CHAT_BASE_URL", "")
    chat_api_key = os.getenv("CHAT_API_KEY", "")

    if not chat_api_key:
        return "⚠️ Chat API Key is not configured. Please set it in the AI Settings tab."

    client_kwargs = {"api_key": chat_api_key}
    if chat_base_url:
        client_kwargs["base_url"] = chat_base_url

    try:
        client = OpenAI(**client_kwargs)

        system_prompt = (
            "You are an AI assistant helping a user understand why a semantic vector search returned a specific result. "
            "Explain briefly (in 1-3 sentences) the conceptual connection between the user's search query and the matched text. "
            "If they are conceptually related (e.g. human trafficking and migrant workers), explain the link. "
            "Answer in the same language the user used for their query."
        )

        response = client.chat.completions.create(
            model=chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Search Query: '{query}'\n\nMatched Text from Database:\n'{matched_text}'\n\nWhy did the search engine think this text was a good match for my query?"}
            ],
            max_tokens=150,
            temperature=0.3
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"⚠️ Failed to generate explanation: {e}"
