from fastapi import APIRouter, HTTPException
from app.models import ChatRequest, ChatResponse, DocumentSource
from app.services.embedding import get_embedding
from app.services.vectorstore import vector_store
from app.services.llm import generate_answer

router = APIRouter(prefix="/api/chat", tags=["chat"])

@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Endpoint RAG utama: menerima query & history, mencari chunk relevan di Chroma DB,
    dan memanggil LLM (gpt-4o-mini) dengan menyuntikkan konteks.
    """
    try:
        # 1. Susun query retrieval: gabungkan pesan user terakhir dari history jika multi-turn
        # agar pertanyaan lanjutan (kata ganti / implisit) tetap terhubung ke konteks sebelumnya.
        retrieval_query = req.query
        if req.history:
            last_user_msgs = [h.isi_pesan for h in req.history if h.sender == "user"]
            if last_user_msgs:
                retrieval_query = f"{last_user_msgs[-1]} {req.query}"

        # 2. Embed query menggunakan model embedding Gemini
        query_embedding = get_embedding(retrieval_query)
        
        # 3. Similarity search di Chroma (mengambil top-k, disaring dengan threshold)
        context_matches = vector_store.search(query_embedding)
        
        # 4. Kirim ke LLM beserta history dan konteks
        answer = generate_answer(req.query, context_matches, req.history)
        
        # 4. Susun daftar sumber dokumen yang relevan
        sources = [
            DocumentSource(
                judul=match["judul"],
                kategori=match["kategori"],
                isi_chunk=match["isi_chunk"],
                similarity_score=match["similarity_score"]
            )
            for match in context_matches
        ]
        
        return ChatResponse(
            answer=answer,
            sources=sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
