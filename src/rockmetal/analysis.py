"""Analyses: trends (RQ1), clustering (RQ2), convergence (RQ3) and the popularity model (RQ4)."""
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

ALL_SUBGENRES = "All subgenres"


# ---------------------------------------------------------------- RQ1: trends
def yearly_means(rm, by, feats=C.TREND):
    """by='family' or 'genre': feature averages for every group and year."""
    return (rm.groupBy(by, "year")
              .agg(*[F.avg(c).alias(c) for c in feats], F.count("*").alias("n"))
              .orderBy("year").toPandas())


def trend_tests(sub_year, genre2fam, feats=C.TREND, min_years=8):
    """Linear regression on the yearly averages of every subgenre x feature: slope, p-value, R²."""
    rows = []
    for g, d in sub_year.groupby("genre"):
        d = d.sort_values("year")
        if len(d) < min_years:
            continue
        for feat in feats:
            r = stats.linregress(d["year"], d[feat])
            rows.append({"genre": g, "family": genre2fam[g], "feature": feat,
                         "slope": r.slope, "p": r.pvalue, "r2": r.rvalue ** 2})
    return pd.DataFrame(rows)


def subgenre_order(genre2fam, z=None):
    """Subgenres ordered by family, and by energy within each family."""
    fams = list(C.FAM_COLORS)
    key = (lambda g: (fams.index(genre2fam[g]), -z.loc[g, "energy"])) if z is not None else \
          (lambda g: (fams.index(genre2fam[g]), g))
    return sorted(genre2fam, key=key)


def subgenre_profile_z(rm, genre2fam):
    """Z-scores of each subgenre's average features, relative to the overall rock/metal average."""
    prof = (rm.groupBy("genre").agg(*[F.avg(c).alias(c) for c in C.CLUST_FEATS])
              .toPandas().set_index("genre"))
    z = (prof - prof.mean()) / prof.std()
    return z.loc[subgenre_order(genre2fam, z)]


# ---------------------------------------------------------------- RQ2: clustering
def vectorize(rm):
    """Assemble the features into one vector and standardise it (mean 0, standard deviation 1)."""
    model = Pipeline(stages=[VectorAssembler(inputCols=C.CLUST_FEATS, outputCol="raw_vec"),
                             StandardScaler(inputCol="raw_vec", outputCol="features",
                                            withMean=True, withStd=True)]).fit(rm)
    return model.transform(rm).select("genre", "family", "year", "popularity", "features").cache()


def silhouette_scan(rm_vec, ks=range(2, 11)):
    """Silhouette score of K-Means for every k in ks."""
    ev = ClusteringEvaluator(featuresCol="features", metricName="silhouette")
    rows = [(k, ev.evaluate(KMeans(k=k, seed=42, featuresCol="features").fit(rm_vec).transform(rm_vec)))
            for k in ks]
    return pd.DataFrame(rows, columns=["k", "silhouette"])


def kmeans_vs_labels(rm_vec, k):
    """Compare K-Means clusters with the genre labels (NMI, ARI: 0 = unrelated, 1 = identical)."""
    assigned = (KMeans(k=k, seed=42, featuresCol="features").fit(rm_vec).transform(rm_vec)
                .select("genre", "family", "prediction").toPandas())
    scores = {"k": k,
              "NMI_subgenre": normalized_mutual_info_score(assigned.genre, assigned.prediction),
              "ARI_subgenre": adjusted_rand_score(assigned.genre, assigned.prediction),
              "NMI_family": normalized_mutual_info_score(assigned.family, assigned.prediction)}
    crosstab = pd.crosstab(assigned.genre, assigned.prediction, normalize="index")
    return scores, crosstab


def pca_points(rm_vec, n=15000):
    """Two-component PCA: a sample for plotting, the explained variance and the loadings."""
    pca = PCA(k=2, inputCol="features", outputCol="pc").fit(rm_vec)
    frac = min(1.0, n / rm_vec.count())
    pts = (pca.transform(rm_vec.sample(False, frac, seed=1))
              .select("family", "genre", vector_to_array("pc").alias("pc")).toPandas())
    pts[["pc1", "pc2"]] = pd.DataFrame(pts["pc"].tolist(), index=pts.index)
    loadings = pd.DataFrame(pca.pc.toArray(), index=C.CLUST_FEATS, columns=["PC1", "PC2"])
    return pts.drop(columns="pc"), pca.explainedVariance.toArray(), loadings


# ---------------------------------------------------------------- RQ3: convergence
def _mean_pairwise(X):
    if len(X) < 2:
        return np.nan
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return D[np.triu_indices(len(X), 1)].mean()


def convergence(rm_vec):
    """For every year, the mean distance between the subgenres' average sound vectors
    (a falling distance would mean the subgenres are converging)."""
    yv = (rm_vec.select("genre", "family", "year", vector_to_array("features").alias("v"))
          .select("genre", "family", "year", *[F.col("v")[i].alias(c) for i, c in enumerate(C.CLUST_FEATS)])
          .groupBy("genre", "family", "year").agg(*[F.avg(c).alias(c) for c in C.CLUST_FEATS]).toPandas())
    rows = []
    for y, d in yv.groupby("year"):
        row = {"year": y, ALL_SUBGENRES: _mean_pairwise(d[C.CLUST_FEATS].values)}
        for fam in C.FAM_COLORS:
            row[fam] = _mean_pairwise(d.loc[d.family == fam, C.CLUST_FEATS].values)
        rows.append(row)
    conv = pd.DataFrame(rows).sort_values("year")
    r = stats.linregress(conv.year, conv[ALL_SUBGENRES])
    return conv, {"slope": r.slope, "p": r.pvalue}


# ---------------------------------------------------------------- RQ4: popularity
def popularity_model(rm, num_trees=60, max_depth=10):
    """Predict popularity with a Random Forest; returns RMSE, R² and feature importances."""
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
