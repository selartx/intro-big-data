"""Projenin tüm sabitleri: yollar, sütunlar, tür aileleri, renkler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repo kök klasörü
DATA_DIR = ROOT / "data"                        # ham CSV (git'e girmez)
PROC_DIR = ROOT / "data_processed"              # işlenmiş küçük dosyalar (git'te)
OUT_DIR = ROOT / "outputs"                      # tüm sonuçlar
FIG_DIR = OUT_DIR / "grafikler"                 # PNG grafikler
TABLE_DIR = OUT_DIR / "tablolar"                # sonuç tabloları (CSV)
HTML_DIR = OUT_DIR / "interaktif"               # dashboard ve ağ HTML'leri
SUMMARY = OUT_DIR / "sonuclar.json"            # önemli rakamların özeti
WORK_DIR = ROOT / "work"                        # Spark ara dosyaları (git'e girmez)

DATASET = "amitanshjoshi/spotify-1million-tracks"
YEAR_MIN, YEAR_MAX = 2000, 2023

FEATS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
INTS = ["popularity", "year", "key", "mode", "duration_ms", "time_signature"]
CLUST_FEATS = FEATS + ["duration_min"]
TREND = ["energy", "loudness", "valence", "acousticness", "tempo", "duration_min"]
LABEL = {"danceability": "Dans edilebilirlik", "energy": "Energy", "loudness": "Loudness (dB)",
         "speechiness": "Konuşma oranı", "acousticness": "Akustiklik",
         "instrumentalness": "Enstrümantallik", "liveness": "Canlılık",
         "valence": "Valence (pozitiflik)", "tempo": "Tempo (BPM)", "duration_min": "Süre (dk)"}

# Analizdeki tür aileleri (veride olmayanlar otomatik atlanır)
FAMILY = {
    "Metal": ["metal", "heavy-metal", "black-metal", "death-metal", "metalcore", "grindcore", "industrial"],
    "Rock": ["rock", "hard-rock", "alt-rock", "psych-rock", "grunge", "rock-n-roll", "rockabilly"],
}
# İşlenmiş şarkı dosyasına aileler + adında bunlar geçen türler de konur
KEEP_PATTERN = r"rock|metal|grunge"

PROC_FILES = {
    "tracks": PROC_DIR / "rock_metal_tracks.parquet",        # rock/metal şarkıları
    "counts": PROC_DIR / "genre_year_counts.parquet",        # tüm türler: tür x yıl sayıları
    "profiles": PROC_DIR / "genre_profiles.parquet",         # tüm türler: ortalama ses profili
    "artists": PROC_DIR / "artist_genres.parquet",           # tüm türler: sanatçı x tür şarkı sayısı
}
METADATA = PROC_DIR / "metadata.json"

# Renkler: kategorik slotlar sabit sırayla (renk körlüğüne uygun doğrulanmış palet)
FAM_COLORS = {"Metal": "#257de0", "Rock": "#f47230"}
OTHER = "#b9b9b9"
SEQ_STEPS = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
DIV_STEPS = ["#257de0", "#efefef", "#ec4647"]
INK = "#191919"
MUTED = "#666666"
