from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import chat, documents

app = FastAPI(
    title="Layanan AI RAG Pendamping Petani & UMKM Kelapa",
    description="Sistem AI RAG berbasis FastAPI, Chroma, dan OpenAI",
    version="1.0.0"
)

# Konfigurasi CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Registrasi router
app.include_router(chat.router)
app.include_router(documents.router)

@app.get("/health", tags=["health"])
async def health_check():
    """Endpoint untuk mengecek status kesehatan layanan RAG."""
    return {"status": "healthy", "message": "Layanan AI RAG berjalan dengan baik"}
