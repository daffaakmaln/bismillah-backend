# api/index.py - VERCEL DEPLOYMENT VERSION

from fastapi import FastAPI, HTTPException, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO
import google.generativeai as genai
import json
import os
import random 
import urllib.parse 
from typing import List, Optional
from pydantic import BaseModel, Field 
import re

# --- KONFIGURASI ---
app = FastAPI(
    title="SmartMom Backend API",
    docs_url=None, 
    redoc_url=None
)

# Ambil API key dari Vercel Environment Variable
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("⚠️ GEMINI_API_KEY tidak ditemukan!")
    GEMINI_CONFIGURED = False
else:
    print(f"✅ API Key loaded: {GEMINI_API_KEY[:10]}...{GEMINI_API_KEY[-4:]}")
    GEMINI_CONFIGURED = True
    
# *** PENTING: Hapus konfigurasi global genai.configure() ***
# genai.configure(api_key=GEMINI_API_KEY) TIDAK diperlukan lagi
# dan dihindari dalam serverless.

# CORS - Izinkan semua origin untuk production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prompt Vision (Tetap Sama)
PROMPT_VISION = """
Anda adalah Ahli Gizi AI Profesional. Tugas Anda adalah menganalisis gambar makanan ini.
1. Identifikasi SEMUA komponen makanan di piring.
2. Perkirakan porsi (gunakan satuan umum: mangkok, potong, atau gram).
3. Hitung total Kalori (kcal) dan makronutrien (Protein, Lemak, Karbohidrat dalam gram).

Sajikan hasil analisis Anda HANYA dalam format JSON untuk memudahkan pemprosesan. JANGAN tambahkan teks lain di luar blok JSON. Gunakan struktur berikut:
{
  "total_kalori_kcal": [angka],
  "komponen_makanan": [
    {"nama": "...", "porsi": "...", "kalori_kcal": [angka], "protein_g": [angka], "lemak_g": [angka], "karbohidrat_g": [angka]}
  ],
  "saran_gizi_singkat": "..."
}
"""

# --- MODELS (Tetap Sama) ---
class MakroDetail(BaseModel):
    kalori: float
    protein: float
    lemak: float
    karbo: float

class Manfaat(BaseModel):
    teks: str
    status: str = Field(default="optimal")

class SlotMenu(BaseModel):
    nama_menu: str
    deskripsi: str
    nutrisi: MakroDetail
    manfaat: List[Manfaat]
    url_gambar: str 

class MenuHarianResponse(BaseModel):
    minggu_ke: str = "Minggu Ke-24"
    total_kalori: float
    total_protein: float
    total_besi: float
    omega3_status: str
    menu_sarapan: SlotMenu
    menu_siang: SlotMenu
    menu_malam: SlotMenu

class GantiMenuRequest(BaseModel):
    slot_to_ganti: str = Field(..., description="e.g., 'Sarapan', 'Siang', 'Malam', atau 'ALL'")
    menu_harian_saat_ini: Optional[MenuHarianResponse] = None
    calorie_limit: Optional[float] = None 
    
class SingleMenuRequest(BaseModel):
    slot_to_generate: str = Field(..., description="Slot waktu yang akan digenerate: 'Sarapan', 'Siang', atau 'Malam'")
    calorie_limit: Optional[float] = None

class KomponenGiziAnalisis(BaseModel):
    nama: str
    porsi: str
    kalori_kcal: float
    protein_g: float
    lemak_g: float
    karbohidrat_g: float

class AnalisisGiziResponse(BaseModel):
    total_kalori_kcal: float
    komponen_makanan: List[KomponenGiziAnalisis]
    saran_gizi_singkat: str

# --- HELPER FUNCTIONS ---
def generate_ai_image_url(prompt: str) -> str:
    """Simulasi URL gambar AI untuk menghindari caching."""
    encoded_prompt = urllib.parse.quote(prompt)
    return f"https://source.unsplash.com/random/400x300/?healthy_food,{encoded_prompt}&{random.randint(1000, 9999)}"

def generate_gemini_prompt(slot_nama: str, limit: float) -> str:
    """Membuat prompt khusus berdasarkan batasan kalori. (Tetap Sama)"""
    return f"""
Anda adalah Ahli Gizi AI. Buatkan satu ide menu lengkap yang cocok untuk wanita hamil pada slot makan '{slot_nama}'.
Menu ini HARUS memiliki total kalori SANGAT DEKAT dengan {limit:.0f} kkal.
Sajikan hasilnya HANYA dalam format JSON. JANGAN tambahkan teks lain.
Pastikan semua nilai nutrisi adalah angka (tipe float) dan kalori total mendekati target.

Struktur JSON yang WAJIB digunakan:
{{
  "nama_menu": "[Nama unik dan deskriptif]",
  "deskripsi": "[Deskripsi resep, 2-3 kalimat]",
  "kalori": {limit:.1f},
  "protein": [float, gram],
  "lemak": [float, gram],
  "karbo": [float, gram],
  "manfaat": ["Manfaat 1", "Manfaat 2", "Manfaat 3"]
}}
"""

def call_gemini_for_menu_detail(slot_nama: str, limit: float) -> dict:
    """Memanggil Gemini API untuk menghasilkan detail menu."""
    if not GEMINI_API_KEY:
        # Jika API Key hilang di Vercel, langsung return fallback
        return {
            "nama_menu": f"Menu Sehat {slot_nama} (No API)",
            "deskripsi": "Gagal koneksi AI, periksa GEMINI_API_KEY di Vercel Env.",
            "kalori": limit, "protein": 18.0, "lemak": 10.0, "karbo": 40.0,
            "manfaat": ["Gagal AI", "Perlu Konfigurasi"]
        }
    
    prompt = generate_gemini_prompt(slot_nama, limit)
    
    try:
        # KOREKSI KRUSIAL: Inisialisasi Klien di dalam fungsi menggunakan API Key
        client = genai.Client(api_key=GEMINI_API_KEY)
        model = client.models.get('gemini-1.5-flash')
        # Atau: model = genai.GenerativeModel('gemini-1.5-flash', api_key=GEMINI_API_KEY)
        
        response = model.generate_content(prompt)
        
        json_text = response.text.strip()
        json_text = re.sub(r'```json\s*|```', '', json_text, flags=re.IGNORECASE).strip()

        return json.loads(json_text)
        
    except Exception as e:
        print(f"❌ Error calling Gemini for menu generation: {e}")
        # Fallback manual jika Gemini gagal karena network atau JSON error
        return {
            "nama_menu": f"Menu Sehat {slot_nama} (Fallback)",
            "deskripsi": "Menu sehat dan bergizi untuk ibu hamil. (AI Gagal/Network Error)",
            "kalori": limit, "protein": 18.0, "lemak": 10.0, "karbo": 40.0,
            "manfaat": ["Kaya nutrisi", "Baik untuk ibu dan bayi"]
        }

def generate_random_menu(slot_nama: str, calorie_limit: Optional[float] = None) -> SlotMenu:
    # ... (Logika generate_random_menu tetap sama) ...
    if calorie_limit is None or calorie_limit == 0:
        if slot_nama == "Sarapan": 
            limit = 320.0
        elif slot_nama == "Siang": 
            limit = 450.0
        elif slot_nama == "Malam": 
            limit = 380.0
        else: 
            limit = 400.0
    else:
        limit = calorie_limit

    menu_data = call_gemini_for_menu_detail(slot_nama, limit)
    url_gambar_ai = generate_ai_image_url(f"delicious healthy {menu_data.get('nama_menu', 'Menu Sehat')}")

    manfaat_list = [
        Manfaat(teks=teks, status="optimal") for teks in menu_data.get("manfaat", [])
    ]
    
    return SlotMenu(
        nama_menu=menu_data.get("nama_menu", "Menu Sehat"), 
        deskripsi=menu_data.get("deskripsi", "Deskripsi menu"),
        nutrisi=MakroDetail(
            kalori=menu_data.get("kalori", limit), 
            protein=menu_data.get("protein", 0.0), 
            lemak=menu_data.get("lemak", 0.0), 
            karbo=menu_data.get("karbo", 0.0)
        ),
        manfaat=manfaat_list,
        url_gambar=url_gambar_ai 
    )

def calculate_totals(sarapan: SlotMenu, siang: SlotMenu, malam: SlotMenu):
    """Menghitung total gizi harian dari ketiga slot."""
    total_kal = sarapan.nutrisi.kalori + siang.nutrisi.kalori + malam.nutrisi.kalori
    total_prot = sarapan.nutrisi.protein + siang.nutrisi.protein + malam.nutrisi.protein
    return total_kal, total_prot, 27.0, "Optimal"

# --- ENDPOINTS ---
@app.get("/")
def root():
    # ... (Endpoint root tetap sama) ...
    return {
        "status": "ok",
        "service": "SmartMom Backend API",
        "version": "1.0",
        "endpoints": {
            "health": "/health",
            "analyze_food": "/analyze-food/",
            "menu_harian": "/api/menu-harian",
            "single_menu": "/api/generate-single-menu"
        }
    }

@app.get("/health")
def health_check():
    # ... (Endpoint health_check tetap sama) ...
    return {"status": "healthy", "gemini_configured": bool(GEMINI_API_KEY)}

@app.post("/analyze-food/", response_model=AnalisisGiziResponse)
async def analyze_food(file: UploadFile = File(...)):
    print(f"📸 Menerima file: {file.filename}, Content-Type: {file.content_type}")
    
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar.")

    try:
        image_data = await file.read()
        image = Image.open(BytesIO(image_data))
        image.verify()
        image = Image.open(BytesIO(image_data))

        # KOREKSI KRUSIAL: Inisialisasi model di dalam fungsi
        client = genai.Client(api_key=GEMINI_API_KEY)
        model = client.models.get('gemini-1.5-flash')
        
        response = model.generate_content([PROMPT_VISION, image])
        
        # ... (Sisa logika tetap sama)
        json_text = response.text.strip()
        json_text = re.sub(r'```json\s*|```', '', json_text, flags=re.IGNORECASE).strip()
        data = json.loads(json_text)
        
        if "total_kalori_kcal" not in data or "komponen_makanan" not in data:
             raise ValueError("Response dari AI tidak memiliki field yang diperlukan.")
             
        return data

    except json.JSONDecodeError as json_err:
        raise HTTPException(status_code=500, detail=f"Gagal memproses JSON dari AI: {json_err}")
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Unexpected Error: {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail=f"Analisis gagal: {str(e)}")

@app.post("/api/menu-harian", response_model=MenuHarianResponse)
async def generate_menu_harian(request: GantiMenuRequest = Body(...)):
    # ... (Logika Endpoint Menu Harian tetap sama)
    if request.slot_to_ganti == "ALL":
        total_target = 1200.0
        limit_sarapan = total_target * 0.25
        limit_siang = total_target * 0.40
        limit_malam = total_target * 0.35
        
        current_menu = MenuHarianResponse(
            minggu_ke="Minggu Ke-24 (AI Generated)",
            total_kalori=0.0, total_protein=0.0, total_besi=0.0, omega3_status="",
            menu_sarapan=generate_random_menu("Sarapan", limit_sarapan), 
            menu_siang=generate_random_menu("Siang", limit_siang),
            menu_malam=generate_random_menu("Malam", limit_malam),
        )
    else:
        current_menu = request.menu_harian_saat_ini or MenuHarianResponse(
            minggu_ke="Minggu Ke-24 (AI Generated)", 
            total_kalori=0.0, total_protein=0.0, total_besi=0.0, omega3_status="",
            menu_sarapan=generate_random_menu("Sarapan"), 
            menu_siang=generate_random_menu("Siang"),
            menu_malam=generate_random_menu("Malam"),
        )
        
        limit = request.calorie_limit
        
        if request.slot_to_ganti == "Sarapan":
            current_menu.menu_sarapan = generate_random_menu("Sarapan", limit) 
        elif request.slot_to_ganti == "Siang":
            current_menu.menu_siang = generate_random_menu("Siang", limit)
        elif request.slot_to_ganti == "Malam":
            current_menu.menu_malam = generate_random_menu("Malam", limit)
        else:
            raise HTTPException(status_code=400, detail="Slot menu tidak valid.")
    
    total_kal, total_prot, total_besi, omega3 = calculate_totals(
        current_menu.menu_sarapan, current_menu.menu_siang, current_menu.menu_malam
    )
    
    current_menu.total_kalori = total_kal
    current_menu.total_protein = total_prot
    current_menu.total_besi = total_besi
    current_menu.omega3_status = omega3
    
    return current_menu

@app.post("/api/generate-single-menu", response_model=SlotMenu)
async def generate_single_menu(request: SingleMenuRequest = Body(...)):
    # ... (Logika Endpoint Single Menu tetap sama)
    slot_nama = request.slot_to_generate
    limit = request.calorie_limit
    
    if slot_nama not in ["Sarapan", "Siang", "Malam"]:
        raise HTTPException(status_code=400, detail="Slot menu harus 'Sarapan', 'Siang', atau 'Malam'.")
        
    try:
        new_menu = generate_random_menu(slot_nama, limit)
        return new_menu
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal menghasilkan menu: {e}")


# Vercel Serverless Handler dengan Mangum
from mangum import Mangum

handler = Mangum(app)                   