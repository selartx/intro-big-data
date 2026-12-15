"""Project-wide constants: paths, columns, genre families and colours."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]      # repository root
DATA_DIR = ROOT / "data"                        # raw CSV (not committed to git)
PROC_DIR = ROOT / "data_processed"              # small processed files (committed)
OUT_DIR = ROOT / "outputs"                      # all results
FIG_DIR = OUT_DIR / "figures"                   # PNG charts
TABLE_DIR = OUT_DIR / "tables"                  # result tables (CSV)
HTML_DIR = OUT_DIR / "interactive"              # dashboard and network HTML pages
SUMMARY = OUT_DIR / "results.json"              # summary of the key numbers
WORK_DIR = ROOT / "work"                        # Spark intermediate files (not committed)

DATASET = "amitanshjoshi/spotify-1million-tracks"
YEAR_MIN, YEAR_MAX = 2000, 2023

FEATS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]
INTS = ["popularity", "year", "key", "mode", "duration_ms", "time_signature"]
CLUST_FEATS = FEATS + ["duration_min"]
TREND = ["energy", "loudness", "valence", "acousticness", "tempo", "duration_min"]
LABEL = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness (dB)",
         "speechiness": "Speechiness", "acousticness": "Acousticness",
         "instrumentalness": "Instrumentalness", "liveness": "Liveness",
         "valence": "Valence (positivity)", "tempo": "Tempo (BPM)", "duration_min": "Duration (min)",
         "year": "Release year"}

# Genre families used in the analysis (genres missing from the data are skipped automatically)
FAMILY = {
    "Metal": ["metal", "heavy-metal", "black-metal", "death-metal", "metalcore", "grindcore", "industrial"],
    "Rock": ["rock", "hard-rock", "alt-rock", "psych-rock", "grunge", "rock-n-roll", "rockabilly"],
}
OTHER_FAMILY = "Other"
# The processed track file also keeps every genre whose name matches this pattern
KEEP_PATTERN = r"rock|metal|grunge"

PROC_FILES = {
    "tracks": PROC_DIR / "rock_metal_tracks.parquet",        # rock/metal tracks
    "counts": PROC_DIR / "genre_year_counts.parquet",        # all genres: track counts per genre and year
    "profiles": PROC_DIR / "genre_profiles.parquet",         # all genres: average sound profile
    "artists": PROC_DIR / "artist_genres.parquet",           # all genres: track counts per artist and genre
}
METADATA = PROC_DIR / "metadata.json"

# Colours: categorical slots in a fixed order (palette checked for colour-blind safety)
FAM_COLORS = {"Metal": "#257de0", "Rock": "#f47230"}
OTHER = "#b9b9b9"
SEQ_STEPS = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
DIV_STEPS = ["#257de0", "#efefef", "#ec4647"]
INK = "#191919"
MUTED = "#666666"
