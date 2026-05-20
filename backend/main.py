import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
# MENGGUNAKAN SDK TERBARU GOOGLE
from google import genai
from google.genai import types
from PIL import Image
import io
import json

from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="Abugida Character Recognizer API")

# Mengizinkan Frontend mengakses Backend (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Inisialisasi Client Gemini SDK Terbaru
# MENGAMBIL API KEY DARI VENV ENVIRONMENT VARIABLE
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("ERROR: API Key Gemini tidak ditemukan di Environment Variable!")
    raise ValueError("GEMINI_API_KEY belum diatur.")

try:
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={'api_version': 'v1'}
    )
except Exception as e:
    print(f"Gagal menginisialisasi Gemini Client: {e}")

@app.get("/")
def read_root():
    return {"status": "Backend Berjalan Lancar dengan SDK Baru"}

PATH_PANDUAN = "tabel_panduan.png"
try:
    gambar_panduan = Image.open(PATH_PANDUAN)
except Exception as e:
    print(f"Peringatan: Gambar panduan tidak ditemukan! {e}")
    gambar_panduan = None

@app.post("/predict")
async def predict_character(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")
    
    try:
        image_bytes = await file.read()
        image_user = Image.open(io.BytesIO(image_bytes))
        
        # PERTEGAS PROMPT: Beritahu AI bahwa ada gambar panduan sebagai referensi utama
        prompt = """
        Kamu adalah pakar paleografi dan pembaca Aksara Abugida yang sangat teliti.
        Tugasmu adalah mengidentifikasi karakter tunggal pada Gambar Input User.
        
        Gunakan Gambar Tabel Panduan yang disediakan sebagai referensi utama pencocokan bentuk lekukan karakter dan bunyinya. 
        Perhatikan baik-baik perbedaan detail kecil (seperti jumlah lekukan atau arah garis) antara aksara yang mirip (misal: Ka, Ma, Ta, Ga).
        
        Berikan jawaban langsung dalam format JSON murni tanpa bungkus markdown. Struktur:
        {
          "karakter_terdeteksi": "Nama Aksara / Jenis Aksara",
          "bunyi": "Bunyi vokal atau konsonan dari karakter tersebut",
          "deskripsi": "Penjelasan singkat lekukan karakter ini berdasarkan tabel panduan",
          "tingkat_kepercayaan": 0.95
        }
        """
        
        # SUSUN INPUT MULTIMODAL (Kirim Gambar Panduan + Gambar User)
        if gambar_panduan:
            isi_konten = [prompt, gambar_panduan, image_user]
            # Kita beri petunjuk eksplisit mana yang panduan mana yang input
            prompt_tambahan = "\nCatatan: Gambar pertama adalah 'Gambar Tabel Panduan'. Gambar kedua adalah 'Gambar Input User'."
            isi_konten[0] = prompt + prompt_tambahan
        else:
            isi_konten = [prompt, image_user]
        
        response = client.models.generate_content(
            model='gemini-3.5-flash', 
            contents=isi_konten
        )
        
        raw_text = response.text.strip()
        if raw_text.startswith("```json"):
            raw_text = raw_text.split("```json")[1].split("```")[0].strip()
        elif raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1].split("```")[0].strip()
            
        result_json = json.loads(raw_text)
        return result_json

    except Exception as e:
        print(f"ERROR DETECTED: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Terjadi kesalahan: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)