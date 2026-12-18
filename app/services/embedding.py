import google.generativeai as genai
from typing import List
from app.config import settings

# Konfigurasi Google Gemini API Key
genai.configure(api_key=settings.gemini_api_key)

def get_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Mendapatkan list vektor embedding menggunakan Google Gemini API (dengan batching maks 50 chunk per request).
    """
    if not texts:
        return []

    all_embeddings: List[List[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        # task_type='retrieval_document' digunakan untuk chunking dokumen sumber
        result = genai.embed_content(
            model=settings.embedding_model,
            content=batch,
            task_type="retrieval_document"
        )
        all_embeddings.extend(result['embedding'])

    return all_embeddings

def get_embedding(text: str) -> List[float]:
    """
    Mendapatkan vektor embedding tunggal untuk query pencarian.
    """
    # task_type='retrieval_query' dioptimalkan untuk kalimat pertanyaan/query
    result = genai.embed_content(
        model=settings.embedding_model,
        content=text,
        task_type="retrieval_query"
    )
    return result['embedding']
