"""Two genre networks:
1) Sound-similarity network: cosine similarity between the genres' average sound vectors (a kNN graph).
2) Artist-sharing network: the same artist appearing in two genres (shared artists, Jaccard).
"""
import itertools

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


# ---------------------------------------------------------------- shared helpers
def add_communities(G, weight="weight"):
    """Detect communities with greedy modularity; store them on the nodes and return (communities, modularity)."""
    comms = nx.algorithms.community.greedy_modularity_communities(G, weight=weight)
    nx.set_node_attributes(G, {n: i for i, c in enumerate(comms) for n in c}, "community")
    q = nx.algorithms.community.modularity(G, comms, weight=weight)
    return comms, q


def community_table(comms, genre2fam):
    """One row per community that contains rock/metal genres."""
    rows = []
    for i, c in enumerate(comms):
        rm_ = sorted(g for g in c if g in genre2fam)
        if rm_:
            rows.append({"community": i, "rock/metal": ", ".join(rm_),
                         "other genres": ", ".join(sorted(set(c) - set(rm_)))})
    return pd.DataFrame(rows)


def layout(G, seed=42):
    if G.number_of_nodes() == 0:
        return {}
    k = 1.2 / np.sqrt(G.number_of_nodes())
    return nx.spring_layout(G, weight="weight", seed=seed, k=k, iterations=200)


def write_pyvis(G, path, title_fn):
    """Write an interactive HTML version of the network."""
    from pyvis.network import Network
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color=C.INK, cdn_resources="in_line")
    nmax = max([G.nodes[n].get("n", 1) for n in G] + [1])
    for n in G:
        fam = G.nodes[n].get("family", C.OTHER_FAMILY)
        net.add_node(n, label=n, color=C.FAM_COLORS.get(fam, C.OTHER),
                     size=8 + 25 * G.nodes[n].get("n", 1) / nmax, title=title_fn(n))
    for a, b, d in G.edges(data=True):
        net.add_edge(a, b, value=d["weight"], title=d.get("title", f"{d['weight']:.2f}"))
    net.write_html(str(path), notebook=False)


# ---------------------------------------------------------------- 1) sound-similarity network
def cosine_similarity(gvec):
    M = gvec[C.CLUST_FEATS].values
    Mn = M / np.linalg.norm(M, axis=1, keepdims=True)
    return pd.DataFrame(Mn @ Mn.T, index=gvec.index, columns=gvec.index)


def sound_graph(gvec, genre2fam, k=4):
    """Link every genre to the k genres that sound most similar."""
    S = cosine_similarity(gvec)
    G = nx.Graph()
    for g in S.index:
        G.add_node(g, family=genre2fam.get(g, C.OTHER_FAMILY), n=int(gvec.loc[g, "n"]))
        for h in S.loc[g].drop(g).nlargest(k).index:
            G.add_edge(g, h, weight=float(S.loc[g, h]), title=f"sound similarity {S.loc[g, h]:.2f}")
    return G, S


def nearest_outside(S, genre2fam, order, n=3):
    """The n closest genres outside rock/metal for every rock/metal subgenre."""
    rm_genres = list(genre2fam)
    return pd.DataFrame({"closest genres outside rock/metal": {
        g: ", ".join(f"{h} ({S.loc[g, h]:.2f})"
                     for h in S.loc[g].drop(rm_genres, errors="ignore").nlargest(n).index)
        for g in order}})


# ---------------------------------------------------------------- 2) artist-sharing network
def artist_overlap(artists):
    """Number of shared artists and Jaccard similarity for every pair of genres."""
    sets = artists.groupby("genre")["artist_name"].apply(set)
    rows = []
    for a, b in itertools.combinations(sorted(sets.index), 2):
        shared = len(sets[a] & sets[b])
        union = len(sets[a] | sets[b])
        rows.append({"a": a, "b": b, "shared": shared, "jaccard": shared / union if union else 0.0})
    return pd.DataFrame(rows), sets.apply(len)


def artist_graph(overlap, n_artists, genre2fam, min_shared=3, k=4):
    """Link every genre to the k genres with the highest shared-artist Jaccard (at least min_shared artists)."""
    ov = overlap[overlap["shared"] >= min_shared]
    G = nx.Graph()
    for g, cnt in n_artists.items():
        G.add_node(g, family=genre2fam.get(g, C.OTHER_FAMILY), n=int(cnt))
    both = pd.concat([ov.rename(columns={"a": "g", "b": "h"}), ov.rename(columns={"b": "g", "a": "h"})])
    for g, d in both.groupby("g"):
        for _, r in d.nlargest(k, "jaccard").iterrows():
            G.add_edge(g, r["h"], weight=float(r["jaccard"]), shared=int(r["shared"]),
                       title=f"{int(r['shared'])} shared artists, Jaccard {r['jaccard']:.3f}")
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    return G


def compare_sound_vs_artists(S, overlap):
    """Do genres that sound alike also share artists? Spearman correlation over all genre pairs."""
    df = overlap.copy()
    df["sound_similarity"] = [S.loc[a, b] for a, b in zip(df.a, df.b)]
    rho, p = stats.spearmanr(df["sound_similarity"], df["jaccard"])
    return df, {"spearman_rho": float(rho), "p": float(p), "n_pairs": len(df)}


def crossover_artists(artists, genre2fam, top=20):
    """Rock/metal artists that appear in more than one genre, and their share of all rock/metal artists."""
    rm_artists = set(artists.loc[artists.genre.isin(list(genre2fam)), "artist_name"])
    a = artists[artists.artist_name.isin(rm_artists)]
    g = (a.groupby("artist_name")
          .agg(n_genres=("genre", "nunique"), tracks=("n", "sum"),
               genres=("genre", lambda s: ", ".join(sorted(s))))
          .query("n_genres >= 2")
          .sort_values(["n_genres", "tracks"], ascending=False))
    share = len(g) / max(1, len(rm_artists))
    return g.head(top), share
