"""Data layer: find or download the raw data, clean it with Spark, build and load the processed files."""
import datetime
import glob
import json
import os
import re
import subprocess
import sys
import time

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import config as C


# ---------------------------------------------------------------- find / download the raw data
def _first_csv(folder):
    hits = sorted(glob.glob(os.path.join(str(folder), "**", "*.csv"), recursive=True),
                  key=os.path.getsize, reverse=True)
    return hits[0] if hits else None


def local_csv():
    """The raw CSV attached on Kaggle or placed in data/ (None if there is none)."""
    for folder in ["/kaggle/input", C.DATA_DIR]:
        if os.path.isdir(folder) and (p := _first_csv(folder)):
            return p
    return None


def download_csv():
    """Download the raw data from Kaggle: first with kagglehub, then via the direct link. No account needed."""
    try:
        try:
            import kagglehub
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
            import kagglehub
        print("Downloading the raw data with kagglehub...")
        if p := _first_csv(kagglehub.dataset_download(C.DATASET)):
            return p
    except Exception as e:
        print("kagglehub download failed:", e, "| trying the direct link...")
    import requests
    import zipfile
    C.DATA_DIR.mkdir(exist_ok=True)
    zpath = C.DATA_DIR / "dataset.zip"
    url = f"https://www.kaggle.com/api/v1/datasets/download/{C.DATASET}"
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(zpath, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(C.DATA_DIR)
    zpath.unlink()
    if p := _first_csv(C.DATA_DIR):
        return p
    raise FileNotFoundError("Could not download the data. You can place the CSV in the data/ folder manually.")


def processed_ready():
    return all(p.exists() for p in C.PROC_FILES.values())


def resolve_mode(force_raw=False):
    """'processed': run from the processed files in the repository (no download).
    'raw': rebuild everything from the raw CSV (downloads it if it is not available locally)."""
    csv = local_csv()
    if processed_ready() and not force_raw and csv is None:
        return "processed", None
    return "raw", csv or download_csv()


# ---------------------------------------------------------------- process the raw data (Spark)
def load_raw_clean(spark, csv_path):
    """Read the raw CSV, cast the column types and clean it. Returns (DataFrame, statistics dict)."""
    # Read every column as a string and cast the types ourselves, so that commas and quotes
    # inside track names cannot break the schema.
    raw = spark.read.csv(str(csv_path), header=True, inferSchema=False, multiLine=True, quote='"', escape='"')
    drop = [c for c in raw.columns if c in ("", "_c0") or c.lower().startswith("unnamed")]
    df = raw.drop(*drop)
    missing = [c for c in C.FEATS + C.INTS + ["genre", "track_id", "artist_name", "track_name"]
               if c not in df.columns]
    assert not missing, f"Expected columns are missing: {missing}. Columns found: {df.columns}"
    for c in C.FEATS:
        df = df.withColumn(c, F.col(c).cast("double"))
    for c in C.INTS:
        df = df.withColumn(c, F.col(c).cast("int"))
    df = df.withColumn("genre", F.lower(F.trim("genre")))

    n_raw = df.count()
    clean = (df.dropna(subset=C.FEATS + ["year", "genre", "track_id", "popularity", "duration_ms"])
               .filter(F.col("year").between(C.YEAR_MIN, C.YEAR_MAX))
               .filter((F.col("tempo") > 0) & (F.col("duration_ms") > 30_000))
               .dropDuplicates(["track_id", "genre"])
               .withColumn("duration_min", F.col("duration_ms") / 60000))
    stats = {"raw_rows": n_raw, "clean_rows": clean.count(),
             "unique_tracks": clean.select("track_id").distinct().count(),
             "n_genres": clean.select("genre").distinct().count()}
    stats["removed_rows"] = stats["raw_rows"] - stats["clean_rows"]
    return clean, stats


def _dir_size(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def to_parquet_with_benchmark(spark, csv_path, clean):
    """Write the clean data as Parquet partitioned by year, and time the same query on CSV and Parquet."""
    path = C.WORK_DIR / "spotify_parquet"
    clean.write.mode("overwrite").partitionBy("year").parquet(str(path))

    def bench(frame):
        t = time.time()
        frame.groupBy("genre").agg(F.avg("energy")).collect()
        return round(time.time() - t, 2)

    csv_df = (spark.read.csv(str(csv_path), header=True, multiLine=True, quote='"', escape='"')
                   .withColumn("energy", F.col("energy").cast("double")))
    tracks = spark.read.parquet(str(path)).cache()
    tracks.count()
    bench_tbl = pd.DataFrame({"format": ["CSV", "Parquet"],
                              "query_s": [bench(csv_df), bench(tracks)],
                              "size_MB": [round(os.path.getsize(csv_path) / 1e6, 1), round(_dir_size(path) / 1e6, 1)]})
    return tracks, bench_tbl


def build_processed(tracks, stats):
    """Write the small files the analysis needs into the data_processed/ folder."""
    C.PROC_DIR.mkdir(exist_ok=True)
    present = [r["genre"] for r in tracks.select("genre").distinct().collect()]
    keep = sorted({g for gs in C.FAMILY.values() for g in gs} |
                  {g for g in present if re.search(C.KEEP_PATTERN, g)})

    # 1) Rock/metal tracks: only the columns the analysis uses, float32, zstd compression
    cols = ["artist_name", "genre", "year", "popularity"] + C.CLUST_FEATS
    pdf = tracks.filter(F.col("genre").isin(keep)).select(*cols).toPandas()
    pdf[C.CLUST_FEATS] = pdf[C.CLUST_FEATS].astype("float32")
    pdf[["year", "popularity"]] = pdf[["year", "popularity"]].astype("int16")
    pdf.to_parquet(C.PROC_FILES["tracks"], index=False, compression="zstd")

    # 2) All genres: track counts per genre and year
    (tracks.groupBy("genre", "year").count().toPandas()
        .to_parquet(C.PROC_FILES["counts"], index=False, compression="zstd"))

    # 3) All genres: average of the standardised features, standardised over all tracks
    prep = Pipeline(stages=[VectorAssembler(inputCols=C.CLUST_FEATS, outputCol="raw_vec"),
                            StandardScaler(inputCol="raw_vec", outputCol="features", withMean=True, withStd=True)]
                    ).fit(tracks)
    (prep.transform(tracks)
        .select("genre", vector_to_array("features").alias("v"))
        .select("genre", *[F.col("v")[i].alias(c) for i, c in enumerate(C.CLUST_FEATS)])
        .groupBy("genre").agg(*[F.avg(c).alias(c) for c in C.CLUST_FEATS], F.count("*").alias("n"))
        .toPandas().to_parquet(C.PROC_FILES["profiles"], index=False, compression="zstd"))

    # 4) All genres: track counts per artist and genre (for the artist network)
    (tracks.groupBy("artist_name", "genre").count().withColumnRenamed("count", "n")
        .toPandas().astype({"n": "int32"})
        .to_parquet(C.PROC_FILES["artists"], index=False, compression="zstd"))

    meta = {"source": f"https://www.kaggle.com/datasets/{C.DATASET}",
            "created": datetime.date.today().isoformat(),
            **stats,
            "filters": f"years {C.YEAR_MIN}-{C.YEAR_MAX}, tempo > 0, duration > 30 s, "
                       "duplicate (track_id, genre) pairs removed",
            "rock_metal_genres": keep}
    with open(C.METADATA, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return {k: f"{p.stat().st_size / 1e6:.2f} MB" for k, p in C.PROC_FILES.items()}


# ---------------------------------------------------------------- load the processed data
def load_processed(spark):
    """Load the processed files. Tracks come back as a Spark DataFrame, summaries as pandas."""
    d = {"rm_base": spark.read.parquet(str(C.PROC_FILES["tracks"])).cache(),
         "gyc": pd.read_parquet(C.PROC_FILES["counts"]),
         "gvec": pd.read_parquet(C.PROC_FILES["profiles"]).set_index("genre"),
         "artists": pd.read_parquet(C.PROC_FILES["artists"])}
    d["meta"] = json.load(open(C.METADATA, encoding="utf-8")) if C.METADATA.exists() else {}
    return d


def select_families(rm_base, present_genres):
    """Select the family genres present in the data and add a 'family' column."""
    family = {f: [g for g in gs if g in present_genres] for f, gs in C.FAMILY.items()}
    genre2fam = {g: f for f, gs in family.items() for g in gs}
    fam_map = F.create_map(*[x for g, f in genre2fam.items() for x in (F.lit(g), F.lit(f))])
    rm = (rm_base.filter(F.col("genre").isin(list(genre2fam)))
                 .withColumn("family", fam_map[F.col("genre")]).cache())
    unmapped = sorted(g for g in present_genres if re.search(C.KEEP_PATTERN, g) and g not in genre2fam)
    return rm, family, genre2fam, unmapped
