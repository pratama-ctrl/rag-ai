from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Model data untuk indexing dokumen
class DocumentIndexRequest(BaseModel):
    document_id: int
    judul: str
    kategori: str
    text_content: str

# Model data untuk histori chat
class ChatHistoryItem(BaseModel):
    sender: str  # 'user' atau 'bot'
    isi_pesan: str

# Model data untuk chat request
class ChatRequest(BaseModel):
    query: str
    history: List[ChatHistoryItem] = []

# Model data untuk sumber dokumen dalam respon chat
class DocumentSource(BaseModel):
    judul: str
    kategori: str
    isi_chunk: str
    similarity_score: float

# Model data untuk chat response
class ChatResponse(BaseModel):
    answer: str
    sources: List[DocumentSource]
