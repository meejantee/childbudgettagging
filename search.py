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
    # We query top_k * 3 to give us a pool to rescore using hybrid (sparse) matching
    results_with_scores = (
        db.query(
            SemanticEmbedding,
            (1 - SemanticEmbedding.vector.cosine_distance(query_dense)).label("dense_score")
        )
        .options(joinedload(SemanticEmbedding.budget_line_item))
        .filter(SemanticEmbedding.budget_line_item_id != None)
        .order_by(SemanticEmbedding.vector.cosine_distance(query_dense))
        .limit(top_k * 3)
        .all()
    )

    if not results_with_scores:
        print("No results found.")
        db.close()
        return []

    # Hybrid Scoring
    hybrid_results = []
    for emb, dense_score in results_with_scores:
        # Calculate sparse score
        if query_sparse and emb.sparse_weights:
            sparse_raw = sum(
                float(query_sparse.get(str(tok), query_sparse.get(tok, 0.0))) * float(weight)
                for tok, weight in emb.sparse_weights.items()
            )
            # Normalize sparse roughly (max expected value around 5.0)
            sparse_norm = min(sparse_raw / 5.0, 1.0)
            hybrid_score = (0.75 * float(dense_score)) + (0.25 * sparse_norm)
        else:
            hybrid_score = float(dense_score)

        if hybrid_score >= min_score and emb.budget_line_item:
            hybrid_results.append((hybrid_score, emb))

    # Sort by hybrid score descending and take top_k
    hybrid_results.sort(key=lambda x: x[0], reverse=True)
    top_results = hybrid_results[:top_k]

    formatted_results = []
    for hybrid_score, emb in top_results:
        line_item = emb.budget_line_item

        structured_data = [{
            "Strategic Plan": line_item.strategic_plan,
            "Project Plan": line_item.project_name,
            "Amount": line_item.budget_amount,
            "Ministry": line_item.ministry,
            "Year": line_item.fiscal_year,
            "PF4C Pillar": line_item.pf4c_pillar,
            "Relevance Tier": line_item.relevance_tier
        }]

        formatted_results.append({
            "dense_score": round(hybrid_score, 4), # Outputting the hybrid score as dense_score for UI compatibility
            "thai_text": line_item.enriched_context,
            "sparse_weights_sample": dict(list((emb.sparse_weights or {}).items())[:5]),
            "page_number": line_item.page_number,
            "bounding_box": None,
            "structured_data": structured_data
        })

    db.close()
    return formatted_results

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
