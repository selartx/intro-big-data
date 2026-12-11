"""Rapor için statik grafikler (matplotlib). Her fonksiyon grafiği outputs/ klasörüne PNG olarak kaydeder."""
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from . import config as C

SEQ = mcolors.LinearSegmentedColormap.from_list("seq", C.SEQ_STEPS)
DIV = mcolors.LinearSegmentedColormap.from_list("div", C.DIV_STEPS)


def setup_style():
    for d in (C.FIG_DIR, C.TABLE_DIR, C.HTML_DIR):
        d.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#999999", "font.size": 10})


def save(name):
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


def bar_per_year(per_year):
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.bar(per_year["year"], per_year["count"], color=C.FAM_COLORS["Metal"], width=0.7)
    ax.set_title("Yıllara göre şarkı sayısı (tüm türler)", loc="left")
    ax.set_xlabel("Çıkış yılı"); ax.set_ylabel("Şarkı")
    save("01_sarki_sayisi_yil")


def family_trends(fam_year, feats=C.TREND):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for ax, feat in zip(axes.flat, feats):
        for fam, color in C.FAM_COLORS.items():
            d = fam_year[fam_year["family"] == fam]
            if len(d):
                ax.plot(d["year"], d[feat], color=color, lw=2, label=fam)
                ax.text(d["year"].iloc[-1] + 0.3, d[feat].iloc[-1], fam, color="#444", fontsize=8, va="center")
        ax.set_title(C.LABEL[feat], loc="left", fontsize=10)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Rock ve metal ailelerinde yıllık ortalama ses özellikleri", x=0.01, ha="left", fontsize=12)
    save("02_aile_trendleri")


def _annotated_heatmap(M, xlabels, ylabels, cmap, vmin, vmax, cbar_label, title, name, fmt="{:.1f}"):
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(ylabels) + 1.5))
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=40, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.grid(False)
    if fmt:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7, color=C.INK)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.7)
    ax.set_title(title, loc="left")
    save(name)


def fingerprint(z, genre2fam):
    lim = float(np.nanmax(np.abs(z.values)))
    _annotated_heatmap(z.values, list(z.columns), [f"{g}  ({genre2fam[g]})" for g in z.index],
                       DIV, -lim, lim, "z-skoru (ortalamadan sapma)", "Alt türlerin ses parmak izi",
                       "03_alt_tur_parmak_izi")


def silhouette(scores):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(scores["k"], scores["silhouette"], color=C.FAM_COLORS["Metal"], lw=2, marker="o", ms=6)
    ax.set_title("Küme sayısına göre silhouette skoru", loc="left")
    ax.set_xlabel("k"); ax.set_ylabel("silhouette")
    save("04_silhouette")


def crosstab_heatmap(ct):
    _annotated_heatmap(ct.values, [f"K{c}" for c in ct.columns], list(ct.index), SEQ, 0, ct.values.max(),
                       "türün kümeye düşen payı", "Her alt tür hangi kümelere dağılıyor?",
                       "05_kume_tur_matrisi", fmt=None)


def pca_scatter(pts, ev):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for fam, color in C.FAM_COLORS.items():
        d = pts[pts.family == fam]
        ax.scatter(d.pc1, d.pc2, s=9, color=color, alpha=0.35, label=fam, edgecolors="none")
    ax.legend(frameon=False, markerscale=2.5)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%} varyans)"); ax.set_ylabel(f"PC2 ({ev[1]:.0%} varyans)")
    ax.set_title("Rock/metal şarkıları ses uzayında (PCA, örneklem)", loc="left")
    save("06_pca")


def network(G, pos, title, name, rm_genres):
    fig, ax = plt.subplots(figsize=(12, 10))
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#d0d0d0", width=0.8)
    nmax = max(G.nodes[n]["n"] for n in G)
    for fam, color in list(C.FAM_COLORS.items()) + [("Diğer", C.OTHER)]:
        nodes = [n for n in G if G.nodes[n]["family"] == fam]
        if nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=color, ax=ax,
                                   node_size=[80 + G.nodes[n]["n"] / nmax * 400 for n in nodes],
                                   edgecolors="white", linewidths=1.5, label=fam)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in G if n in rm_genres}, font_size=8,
                            font_color=C.INK, ax=ax)
    nx.draw_networkx_labels(G, pos, labels={n: n for n in G if n not in rm_genres}, font_size=7,
                            font_color=C.MUTED, ax=ax)
    ax.legend(frameon=False, loc="lower left"); ax.axis("off")
    ax.set_title(title, loc="left")
    save(name)


def convergence_plot(conv):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(conv.year, conv["Tüm alt türler"], color=C.MUTED, lw=2, ls="--", label="Tüm alt türler")
    for fam, color in C.FAM_COLORS.items():
        if conv[fam].notna().sum() > 2:
            ax.plot(conv.year, conv[fam], color=color, lw=2, label=f"{fam} içi")
    ax.set_ylabel("ortalama mesafe"); ax.legend(frameon=False, fontsize=8, ncol=3)
    ax.set_title("Alt türler arası ortalama ses mesafesi (düşüş = homojenleşme)", loc="left")
    save("08_homojenlesme")


def sound_vs_artists(pairs, genre2fam):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    is_rm = pairs.a.isin(list(genre2fam)) & pairs.b.isin(list(genre2fam))
    ax.scatter(pairs.loc[~is_rm, "ses_benzerligi"], pairs.loc[~is_rm, "jaccard"], s=10, color=C.OTHER,
               alpha=0.6, edgecolors="none", label="diğer çiftler")
    ax.scatter(pairs.loc[is_rm, "ses_benzerligi"], pairs.loc[is_rm, "jaccard"], s=22,
               color=C.FAM_COLORS["Metal"], edgecolors="white", linewidths=0.8, label="rock/metal içi çiftler")
    ax.set_xlabel("ses benzerliği (cosine)"); ax.set_ylabel("ortak sanatçı (Jaccard)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Ses olarak benzeyen türler sanatçı da paylaşıyor mu?", loc="left")
    save("10_ses_vs_sanatci")


def importances(imp):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=C.FAM_COLORS["Metal"], height=0.6)
    for i, v in enumerate(imp.values):
        ax.text(v + 0.003, i, f"{v:.2f}", va="center", fontsize=8, color="#444")
    ax.set_title("Popülerlik modelinde özellik önemleri (rock/metal)", loc="left"); ax.set_xlabel("önem")
    save("09_ozellik_onemleri")


def streaming_plot(snap, feat="energy"):
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for fam, color in C.FAM_COLORS.items():
        d = snap[snap.family == fam]
        ax.plot(d["son_yil"], d[f"kumulatif_{feat}"], color=color, lw=2, marker="o", ms=4, label=fam)
    ax.set_xlabel("akıştaki son yıl (her nokta bir mikro-batch)")
    ax.set_ylabel(f"kümülatif ortalama {feat}")
    ax.legend(frameon=False)
    ax.set_title(f"Spark Structured Streaming: veri yıl yıl aktıkça kümülatif ortalama {feat}", loc="left")
    save("11_streaming")
