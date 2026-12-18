from fastapi import APIRouter, HTTPException, status
from app.models import DocumentIndexRequest
from app.services.chunking import chunk_text
from app.services.embedding import get_embeddings
from app.services.vectorstore import vector_store

router = APIRouter(prefix="/api/documents", tags=["documents"])

@router.post("/index", status_code=status.HTTP_201_CREATED)
async def index_document(req: DocumentIndexRequest):
    """
    Menerima teks dokumen, melakukan chunking, membuat embedding,
    dan menyimpannya ke Chroma DB. Mengembalikan id vektor dan isi chunk
    agar dapat disimpan Laravel ke database MySQL.
    """
    try:
        # 1. Chunking teks dokumen menggunakan tiktoken sliding window
        chunks = chunk_text(req.text_content)
        if not chunks:
            return {
                "message": "Dokumen kosong, tidak ada chunk yang diindeks",
                "vector_ids": [],
                "chunks": []
            }
            
        # 2. Ambil embeddings untuk seluruh chunk secara batch
        embeddings = get_embeddings(chunks)
        
        # 3. Simpan ke Chroma DB
        vector_ids = vector_store.add_chunks(
            document_id=req.document_id,
            judul=req.judul,
            kategori=req.kategori,
            chunks=chunks,
            embeddings=embeddings
        )
        
        # Susun pasangan vector_id dan isi_chunk
        chunk_data = []
        for i, (v_id, chunk_text_val) in enumerate(zip(vector_ids, chunks)):
            chunk_data.append({
                "vector_id": v_id,
                "isi_chunk": chunk_text_val,
                "urutan": i
            })
            
        return {
            "message": f"Berhasil mengindeks dokumen. Total chunk: {len(chunks)}",
            "chunks": chunk_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/{document_id}")
async def delete_document(document_id: int):
    """Menghapus semua chunk dokumen dari Chroma DB."""
    try:
        vector_store.delete_by_document_id(document_id)
        return {"message": f"Berhasil menghapus vektor dokumen ID {document_id} dari Chroma DB"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
