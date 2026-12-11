"""Spark Structured Streaming demosu.

Rock/metal şarkıları çıkış yılına göre ayrı dosyalara bölünür ve bir klasöre "yıl yıl geliyormuş gibi"
bırakılır. Spark bu klasörü akış (stream) olarak okur, her mikro-batch'te bir yıllık dosya işler ve aile
bazında kümülatif istatistikleri günceller. Gerçek hayatta bu dosyalar Kafka gibi bir kaynaktan canlı gelir;
kod mantığı aynıdır.
"""
import os
import shutil
import time

import pandas as pd
from pyspark.sql import functions as F

from . import config as C


def run_streaming_demo(spark, rm, feats=("energy", "loudness", "valence")):
    src = C.WORK_DIR / "stream_in"
    ckpt = C.WORK_DIR / "stream_checkpoint"
    for p in (src, ckpt):
        shutil.rmtree(p, ignore_errors=True)
    src.mkdir(parents=True)

    # 1) Kaynak: her yıl ayrı bir dosya; değiştirilme zamanları yıl sırasına göre (Spark eskiden yeniye okur)
    pdf = rm.select("family", "year", *feats).toPandas()
    t0 = time.time() - 10_000
    for i, (y, d) in enumerate(sorted(pdf.groupby("year"))):
        path = src / f"y{int(y)}.parquet"
        d.to_parquet(path, index=False)
        os.utime(path, (t0 + i * 10, t0 + i * 10))
    schema = spark.read.parquet(str(src)).schema

    # 2) Akış: her tetiklemede 1 dosya (= 1 yıl)
    stream = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(str(src))
    agg = stream.groupBy("family").agg(F.count("*").alias("n"), F.max("year").alias("son_yil"),
                                       *[F.sum(c).alias(f"sum_{c}") for c in feats])

    snapshots = []

    def on_batch(batch_df, batch_id):
        for r in batch_df.collect():
            snapshots.append({"batch": batch_id, **r.asDict()})

    q = (agg.writeStream.outputMode("complete").foreachBatch(on_batch)
            .option("checkpointLocation", str(ckpt)).trigger(availableNow=True).start())
    q.awaitTermination()

    snap = pd.DataFrame(snapshots)
    # Her batch'in "son yılı": o ana kadar gelen en yeni yıl (tüm aileler üzerinden)
    snap["son_yil"] = snap.groupby("batch")["son_yil"].transform("max")
    for c in feats:
        snap[f"kumulatif_{c}"] = snap[f"sum_{c}"] / snap["n"]
    snap = snap.drop(columns=[f"sum_{c}" for c in feats]).sort_values(["batch", "family"])

    progress = pd.DataFrame([{"batch": p["batchId"], "girdi_satir": p["numInputRows"],
                              "sure_ms": p["durationMs"].get("triggerExecution")}
                             for p in q.recentProgress if p["numInputRows"] > 0])
    return snap.reset_index(drop=True), progress
