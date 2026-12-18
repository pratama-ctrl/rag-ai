FROM python:3.11-slim

WORKDIR /app

# Install system dependencies jika dibutuhkan oleh ChromaDB/tiktoken
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Salin dan install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Salin seluruh kode aplikasi dan database vektor ChromaDB (data/)
COPY app ./app
COPY data ./data

# Berikan izin tulis pada folder data agar ChromaDB bisa membaca & menulis index baru
RUN mkdir -p /app/data && chmod -R 777 /app/data

# Konfigurasi default RAG (GEMINI_API_KEY wajib diisi di Secrets Hugging Face Space)
ENV CHUNK_SIZE=450 \
    CHUNK_OVERLAP=60 \
    TOP_K=6 \
    SIMILARITY_THRESHOLD=0.3 \
    EMBEDDING_MODEL=models/gemini-embedding-001 \
    LLM_MODEL=gemini-flash-lite-latest \
    CHROMA_PERSIST_DIR=./data

# Gunakan port dari environment cloud (Render/Koyeb/Railway) atau default 8001
EXPOSE 8001

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
