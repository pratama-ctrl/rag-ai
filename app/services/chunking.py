import tiktoken
from typing import List
from app.config import settings

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
    """
    Melakukan chunking teks menggunakan sliding window berdasarkan jumlah token tiktoken.
    Menggunakan encoding cl100k_base (yang dipakai gpt-4o-mini).
    """
    if chunk_size is None:
        chunk_size = settings.chunk_size
    if overlap is None:
        overlap = settings.chunk_overlap

    # Menggunakan encoder cl100k_base
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    
    chunks = []
    if not tokens:
        return chunks
        
    step = chunk_size - overlap
    if step <= 0:
        step = chunk_size  # Pencegahan loop tak terbatas jika overlap >= chunk_size
        
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i : i + chunk_size]
        decoded_chunk = enc.decode(chunk_tokens)
        chunks.append(decoded_chunk.strip())
        
        # Hentikan jika sisa token sudah termuat di chunk ini
        if i + chunk_size >= len(tokens):
            break
            
    return chunks
