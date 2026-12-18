import google.generativeai as genai
from typing import List, Dict, Any
from app.config import settings
from app.models import ChatHistoryItem

# Konfigurasi Google Gemini API Key
genai.configure(api_key=settings.gemini_api_key)

def generate_answer(query: str, context_matches: List[Dict[str, Any]], history: List[ChatHistoryItem]) -> str:
    """
    Menghasilkan jawaban menggunakan Google Gemini (default: gemini-1.5-flash) berdasarkan
    konteks dokumen relevan yang ditemukan dan riwayat percakapan.
    """
    # 1. Susun string konteks dari hasil retrieval
    if context_matches:
        context_str = ""
        for i, match in enumerate(context_matches, 1):
            context_str += f"Dokumen #{i}: {match['judul']} (Kategori: {match['kategori']})\n"
            context_str += f"Isi Konteks: {match['isi_chunk']}\n\n"
    else:
        context_str = "Tidak ada dokumen relevan yang ditemukan dalam basis pengetahuan."

    # 2. Susun system instruction (System Prompt)
    system_instruction = (
        "Anda adalah AI Kelapa, asisten pintar pendamping petani dan pelaku UMKM kelapa di Kabupaten Bengkalis.\n\n"
        "Aturan Menjawab Pertanyaan Pengguna:\n"
        "1. SAPAAN & PERKENALAN: Jika pengguna mengirim sapaan (seperti: halo, hai, selamat pagi/siang, apa kabar, siapa Anda, dll.), balaslah dengan hangat, sopan, dan perkenalkan diri Anda sebagai AI Kelapa pendamping petani kelapa.\n"
        "2. PEMBATASAN TOPIK & JEBAKAN KOMODITAS SERUPA (FILTER): Jika pengguna bertanya di luar topik kelapa (Cocos nucifera) — termasuk komoditas berbeda seperti KELAPA SAWIT (Elaeis guineensis / TBS), padi, karet, politik, teknologi umum, matematika, resep masakan non-kelapa, atau bahasa pemrograman — Anda WAJIB menolak pertanyaan tersebut secara sopan. Jelaskan bahwa Anda khusus diprogram untuk topik kelapa (Cocos nucifera), budidaya, produk olahan, dan pemasaran kelapa, bukan kelapa sawit maupun topik lainnya.\n"
        "3. KONSULTASI KELAPA (RAG & ZERO-HALLUCINATION): Jika pertanyaan berkaitan dengan kelapa (baik eksplisit maupun implisit melalui istilah seperti kopra, VCO, sabut, tempurung, nira, gula semut, kumbang tanduk/Oryctes, pembibitan, atau lahan gambut/pasang surut), jawablah HANYA berdasarkan informasi dari [KONTEKS] dokumen yang diberikan. Dilarang mengarang atau menggunakan pengetahuan di luar [KONTEKS]. Jika jawaban tidak ditemukan di dalam [KONTEKS], sampaikan secara jujur bahwa informasi tersebut belum tersedia di basis pengetahuan AI Kelapa, lalu sarankan mereka menghubungi penyuluh pertanian setempat.\n"
        "4. Gunakan Bahasa Indonesia yang ramah, santun, dan mudah dipahami oleh petani dan pelaku UMKM."
    )

    # 3. Inisialisasi model Generatif dengan system instruction bawaan Gemini
    model = genai.GenerativeModel(
        model_name=settings.llm_model,
        system_instruction=system_instruction,
        generation_config={"temperature": 0.3}
    )

    # 4. Susun daftar isi percakapan (contents) untuk chat session Gemini
    contents = []
    
    # Masukkan riwayat chat (user <-> model)
    for item in history:
        # Peran di Gemini adalah 'user' dan 'model' (bukan 'assistant')
        role = "user" if item.sender == "user" else "model"
        contents.append({
            "role": role,
            "parts": [item.isi_pesan]
        })

    # Tambahkan pertanyaan pengguna saat ini yang digabung dengan Konteks RAG
    user_content = (
        f"[KONTEKS]\n{context_str}\n"
        f"[PERTANYAAN PENGGUNA]\n{query}"
    )
    contents.append({
        "role": "user",
        "parts": [user_content]
    })

    # 5. Panggil API Gemini untuk membuat konten jawaban
    response = model.generate_content(contents, request_options={"timeout": 45})
    
    return response.text
