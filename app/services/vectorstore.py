import chromadb
from typing import List, Dict, Any
from app.config import settings

class VectorStore:
    def __init__(self):
        # Inisialisasi PersistentClient Chroma
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        # Membuat atau mengambil koleksi dengan metrik cosine similarity
        self.collection = self.client.get_or_create_collection(
            name="document_chunks",
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, document_id: int, judul: str, kategori: str, chunks: List[str], embeddings: List[List[float]]) -> List[str]:
        """
        Menyimpan chunk teks beserta embedding-nya ke Chroma DB.
        Mengembalikan list ID unik vektor di Chroma.
        """
        if not chunks:
            return []
            
        ids = [f"doc_{document_id}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "document_id": document_id,
                "judul": judul,
                "kategori": kategori,
                "urutan": i
            }
            for i in range(len(chunks))
        ]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        return ids

    def delete_by_document_id(self, document_id: int):
        """Menghapus seluruh chunk & vektor yang terasosiasi dengan document_id."""
        # Gunakan casting int jika type document_id yang dikirim Laravel berupa string/int
        self.collection.delete(
            where={"document_id": int(document_id)}
        )

    def search(self, query_embedding: List[float], top_k: int = None, threshold: float = None) -> List[Dict[str, Any]]:
        """
        Melakukan similarity search berdasarkan query embedding.
        Menyaring hasil pencarian berdasarkan similarity threshold.
        """
        if top_k is None:
            top_k = settings.top_k
        if threshold is None:
            threshold = settings.similarity_threshold
            
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        matches = []
        if not results or not results["ids"] or not results["ids"][0]:
            return matches
            
        ids = results["ids"][0]
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        
        for i in range(len(ids)):
            # Dalam space 'cosine', distance = 1 - cosine_similarity.
            # Maka similarity = 1 - distance.
            distance = distances[i]
            similarity = 1.0 - distance
            
            if similarity >= threshold:
                matches.append({
                    "vector_id": ids[i],
                    "isi_chunk": documents[i],
                    "judul": metadatas[i]["judul"],
                    "kategori": metadatas[i]["kategori"],
                    "document_id": metadatas[i]["document_id"],
                    "urutan": metadatas[i]["urutan"],
                    "similarity_score": similarity
                })
                
        # Urutkan berdasarkan similarity_score tertinggi
        matches.sort(key=lambda x: x["similarity_score"], reverse=True)
        return matches

# Singleton instance
vector_store = VectorStore()
