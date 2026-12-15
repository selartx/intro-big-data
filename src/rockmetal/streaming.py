"""Spark Structured Streaming demo.

The rock/metal tracks are split into one file per release year and dropped into a folder as if they
arrived year by year. Spark reads the folder as a stream, processes one year's file per micro-batch and
updates cumulative statistics per family. In a real system the files would arrive live from a source
such as Kafka; the code logic would stay the same.
"""
import os
import shutil
import time

import pandas as pd
from pyspark.sql import functions as F

from . import config as C


def run_streaming_demo(spark, rm, feats=("energy", "loudness", "valence")):
    """Run the demo. Returns (cumulative snapshot per batch, progress per batch)."""
    src = C.WORK_DIR / "stream_in"
    ckpt = C.WORK_DIR / "stream_checkpoint"
    for p in (src, ckpt):
        shutil.rmtree(p, ignore_errors=True)
    src.mkdir(parents=True)

    # 1) Source: one file per year; modification times follow the years (Spark reads oldest first)
    pdf = rm.select("family", "year", *feats).toPandas()
    t0 = time.time() - 10_000
    for i, (y, d) in enumerate(sorted(pdf.groupby("year"))):
        path = src / f"y{int(y)}.parquet"
        d.to_parquet(path, index=False)
        os.utime(path, (t0 + i * 10, t0 + i * 10))
    schema = spark.read.parquet(str(src)).schema

    # 2) Stream: one file (= one year) per trigger
    stream = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(str(src))
    agg = stream.groupBy("family").agg(F.count("*").alias("n"), F.max("year").alias("last_year"),
                                       *[F.sum(c).alias(f"sum_{c}") for c in feats])

    snapshots = []

    def on_batch(batch_df, batch_id):
        for r in batch_df.collect():
            snapshots.append({"batch": batch_id, **r.asDict()})

    q = (agg.writeStream.outputMode("complete").foreachBatch(on_batch)
            .option("checkpointLocation", str(ckpt)).trigger(availableNow=True).start())
    q.awaitTermination()

    snap = pd.DataFrame(snapshots)
    # Each batch's "last year": the newest year received so far (over all families)
    snap["last_year"] = snap.groupby("batch")["last_year"].transform("max")
    for c in feats:
        snap[f"cumulative_{c}"] = snap[f"sum_{c}"] / snap["n"]
    snap = snap.drop(columns=[f"sum_{c}" for c in feats]).sort_values(["batch", "family"])

    progress = pd.DataFrame([{"batch": p["batchId"], "input_rows": p["numInputRows"],
                              "duration_ms": p["durationMs"].get("triggerExecution")}
                             for p in q.recentProgress if p["numInputRows"] > 0])
    return snap.reset_index(drop=True), progress
