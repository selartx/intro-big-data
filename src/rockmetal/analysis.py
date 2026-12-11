"""Analizler: trendler (RQ1), kümeleme (RQ2), homojenleşme (RQ3), popülerlik modeli (RQ4)."""
import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator, RegressionEvaluator
from pyspark.ml.feature import PCA, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import RandomForestRegressor
from pyspark.sql import functions as F
from scipy import stats
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from . import config as C


# ---------------------------------------------------------------- RQ1: trendler
def yearly_means(rm, by, feats=C.TREND):
    """by='family' ya da 'genre': her grup ve yıl için özellik ortalamaları."""
    return (rm.groupBy(by, "year")
              .agg(*[F.avg(c).alias(c) for c in feats], F.count("*").alias("n"))
              .orderBy("year").toPandas())


def trend_tests(sub_year, genre2fam, feats=C.TREND, min_years=8):
    """Her alt tür x özellik için yıllık ortalamalara doğrusal regresyon: eğim, p, R²."""
    rows = []
    for g, d in sub_year.groupby("genre"):
        d = d.sort_values("year")
        if len(d) < min_years:
            continue
        for feat in feats:
            r = stats.linregress(d["year"], d[feat])
            rows.append({"genre": g, "family": genre2fam[g], "feature": feat,
                         "egim": r.slope, "p": r.pvalue, "r2": r.rvalue ** 2})
    return pd.DataFrame(rows)


def subgenre_order(genre2fam, z=None):
    """Aile sırasına, aile içinde energy'ye göre sıralı alt tür listesi."""
    fams = list(C.FAM_COLORS)
    key = (lambda g: (fams.index(genre2fam[g]), -z.loc[g, "energy"])) if z is not None else \
          (lambda g: (fams.index(genre2fam[g]), g))
    return sorted(genre2fam, key=key)


def subgenre_profile_z(rm, genre2fam):
    """Alt türlerin ortalama özelliklerinin z-skoru (tüm rock/metal ortalamasına göre)."""
    prof = (rm.groupBy("genre").agg(*[F.avg(c).alias(c) for c in C.CLUST_FEATS])
              .toPandas().set_index("genre"))
    z = (prof - prof.mean()) / prof.std()
    return z.loc[subgenre_order(genre2fam, z)]


# ---------------------------------------------------------------- RQ2: kümeleme
def vectorize(rm):
    """Özellikleri tek vektörde toplayıp standartlaştırır (ortalama 0, std 1)."""
    model = Pipeline(stages=[VectorAssembler(inputCols=C.CLUST_FEATS, outputCol="raw_vec"),
                             StandardScaler(inputCol="raw_vec", outputCol="features",
                                            withMean=True, withStd=True)]).fit(rm)
    return model.transform(rm).select("genre", "family", "year", "popularity", "features").cache()


def silhouette_scan(rm_vec, ks=range(2, 11)):
    ev = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
    rows = [(k, ev.evaluate(KMeans(k=k, seed=42, featuresCol="features").fit(rm_vec).transform(rm_vec)))
            for k in ks]
    return pd.DataFrame(rows, columns=["k", "silhouette"])


def kmeans_vs_labels(rm_vec, k):
    """K-Means kümelerini gerçek tür etiketleriyle karşılaştırır (NMI, ARI: 0 alakasız, 1 birebir)."""
    assigned = (KMeans(k=k, seed=42, featuresCol="features").fit(rm_vec).transform(rm_vec)
                .select("genre", "family", "prediction").toPandas())
    scores = {"k": k,
              "NMI_tur": normalized_mutual_info_score(assigned.genre, assigned.prediction),
              "ARI_tur": adjusted_rand_score(assigned.genre, assigned.prediction),
              "NMI_aile": normalized_mutual_info_score(assigned.family, assigned.prediction)}
    crosstab = pd.crosstab(assigned.genre, assigned.prediction, normalize="index")
    return scores, crosstab


def pca_points(rm_vec, n=15000):
    """2 bileşenli PCA; çizim için örneklem, açıklanan varyans ve yükler."""
    pca = PCA(k=2, inputCol="features", outputCol="pc").fit(rm_vec)
    frac = min(1.0, n / rm_vec.count())
    pts = (pca.transform(rm_vec.sample(False, frac, seed=1))
              .select("family", "genre", vector_to_array("pc").alias("pc")).toPandas())
    pts[["pc1", "pc2"]] = pd.DataFrame(pts["pc"].tolist(), index=pts.index)
    loadings = pd.DataFrame(pca.pc.toArray(), index=C.CLUST_FEATS, columns=["PC1", "PC2"])
    return pts.drop(columns="pc"), pca.explainedVariance.toArray(), loadings


# ---------------------------------------------------------------- RQ3: homojenleşme
def _mean_pairwise(X):
    if len(X) < 2:
        return np.nan
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return D[np.triu_indices(len(X), 1)].mean()


def convergence(rm_vec):
    """Her yıl alt türlerin ortalama ses vektörleri arasındaki ortalama mesafe (düşüş = homojenleşme)."""
    yv = (rm_vec.select("genre", "family", "year", vector_to_array("features").alias("v"))
          .select("genre", "family", "year", *[F.col("v")[i].alias(c) for i, c in enumerate(C.CLUST_FEATS)])
          .groupBy("genre", "family", "year").agg(*[F.avg(c).alias(c) for c in C.CLUST_FEATS]).toPandas())
    rows = []
    for y, d in yv.groupby("year"):
        row = {"year": y, "Tüm alt türler": _mean_pairwise(d[C.CLUST_FEATS].values)}
        for fam in C.FAM_COLORS:
            row[fam] = _mean_pairwise(d.loc[d.family == fam, C.CLUST_FEATS].values)
        rows.append(row)
    conv = pd.DataFrame(rows).sort_values("year")
    r = stats.linregress(conv.year, conv["Tüm alt türler"])
    return conv, {"egim": r.slope, "p": r.pvalue}


# ---------------------------------------------------------------- RQ4: popülerlik
def popularity_model(rm, num_trees=60, max_depth=10):
    """Random Forest ile popülerlik tahmini; RMSE, R² ve özellik önemleri."""
    feats = C.CLUST_FEATS + ["year"]
    data = (VectorAssembler(inputCols=feats, outputCol="x").transform(rm)
            .select("x", F.col("popularity").cast("double").alias("y")))
    train, test = data.randomSplit([0.8, 0.2], seed=42)
    rf = RandomForestRegressor(featuresCol="x", labelCol="y", numTrees=num_trees,
                               maxDepth=max_depth, seed=42).fit(train)
    pred = rf.transform(test)
    ev = RegressionEvaluator(labelCol="y", predictionCol="prediction")
    mean_y = train.agg(F.avg("y")).first()[0]
    metrics = {"RMSE": ev.evaluate(pred, {ev.metricName: "rmse"}),
               "RMSE_baseline": test.select(F.sqrt(F.avg((F.col("y") - mean_y) ** 2))).first()[0],
               "R2": ev.evaluate(pred, {ev.metricName: "r2"})}
    imp = pd.Series(rf.featureImportances.toArray(), index=feats).sort_values()
    return metrics, imp
