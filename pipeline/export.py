"""Étape 4 : calcule les voisins de chaque titre avec tous les auditeurs et écrit les fichiers de l'app.

Usage : python pipeline/export.py dossier_travail
Seuls des totaux sortent d'ici. Un lien entre deux titres exige au moins MIN_COMMON auditeurs communs.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import methods as M  # noqa: E402
from sidetrack.text import fold  # noqa: E402

# Un titre entre au catalogue s'il a 100 auditeurs, ou s'il est l'un des 10 plus écoutés de son artiste
# avec au moins 25 auditeurs : sans cette seconde règle, les scènes moins représentées disparaissent.
MIN_USERS, MIN_TOP, TOP, MIN_COMMON, DEPTH, PER_ARTIST, CAP = 100, 25, 10, 5, 50, 4, 6000
SHRINK, ALPHA = 30, 0.6  # ALPHA plus haut : moins de tubes
MAP_SIZE = 3000


FESTIVE = re.compile(
    r"\b(?:christmas|xmas|noel|santa|jingle|sleigh|navidad|snowman|let it snow|rudolph|winter wonderland|"
    r"mistletoe|silent night|holy night|drummer boy|frosty|weihnacht\w*|reindeer|holly jolly|deck the halls|"
    r"auld lang syne|wonderful time of the year|chestnuts roasting|holiday season|happy holiday|grinch|"
    r"home for the holidays|joy to the world|o come all ye faithful|the first nowell|feliz ano)\b"
)


def festive(tracks, index) -> np.ndarray:
    """Chants de fêtes : repérés par leur titre, ou parce que la moitié de leurs voisins en sont."""
    named = tracks["title"].map(fold).str.contains(FESTIVE).to_numpy()
    flag = named.copy()
    for _ in range(3):
        near = index[:, :20]
        valid = near >= 0
        share = np.where(valid, flag[near], False).sum(1) / np.maximum(valid.sum(1), 1)
        flag = named | (share >= 0.5)
    return flag


def load_matrix(work: str):
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=2")
    con.execute("set preserve_insertion_order=false")
    con.execute(f"set temp_directory='{work}/tmp'")
    plays = con.sql(
        f"""select user_id, track from read_parquet('{work}/plays.parquet')
            qualify row_number() over (partition by user_id order by last_listen desc) <= {CAP}"""
    ).df()
    size = plays.groupby("track").size().rename("n").reset_index()
    names = pd.read_parquet(f"{work}/tracks.parquet", columns=["track", "artist_mbid"])
    size = size.merge(names, on="track").sort_values("n", ascending=False)
    rank = size.groupby("artist_mbid").cumcount()
    catalog = np.sort(size.loc[(size["n"] >= MIN_USERS) | ((size["n"] >= MIN_TOP) & (rank < TOP)), "track"].to_numpy())
    plays = plays[plays["track"].isin(catalog)]
    user_codes = pd.factorize(plays["user_id"])[0]
    cols = np.searchsorted(catalog, plays["track"].to_numpy())
    matrix = sp.csr_matrix((np.ones(len(plays), np.float32), (user_codes, cols)), shape=(user_codes.max() + 1, len(catalog)))
    return matrix, catalog


def neighbors(matrix, artists, batch=256):
    weights = M.user_weights(matrix)
    wpop = np.asarray(matrix.T @ weights).ravel()
    n = matrix.shape[1]
    index = np.full((n, DEPTH), -1, np.int32)
    score = np.zeros((n, DEPTH), np.float32)
    common = np.zeros((n, DEPTH), np.uint16)
    ones = np.ones(matrix.shape[0], np.float32)
    for start in range(0, n, batch):
        idx = np.arange(start, min(start + batch, n))
        raw = M.cooccurrence(matrix, ones, idx)
        s = M.cosine_scores(M.cooccurrence(matrix, weights, idx), wpop, idx, SHRINK, ALPHA)
        s[raw < MIN_COMMON] = -np.inf
        rec = M.pick(s, artists, [[i] for i in idx], n=DEPTH, per_artist=PER_ARTIST)
        rows = np.arange(len(idx))[:, None]
        valid = rec >= 0
        index[idx] = rec
        score[idx] = np.where(valid, s[rows, rec], 0)
        common[idx] = np.where(valid, raw[rows, rec], 0)
    return index, score, common


def artist_names(tracks) -> pd.Series:
    """Nom affiché : le crédit le plus écouté, en évitant ceux qui citent un invité (« Daft Punk feat. X »)."""
    credits = tracks.groupby(["artist_id", "artist"])["users"].sum().reset_index()
    credits["guest"] = credits["artist"].str.contains(r" (?:feat\.?|ft\.?|featuring|with|x|vs\.?|&) ", case=False)
    return credits.sort_values(["guest", "users"], ascending=[True, False]).drop_duplicates("artist_id").set_index("artist_id")["artist"]


def artist_map(matrix, tracks) -> pd.DataFrame:
    """Carte : un point par artiste, proche de ceux qui partagent ses auditeurs."""
    import umap

    vectors = M.embed(matrix, M.user_weights(matrix), 64)
    plain = tracks[~tracks["festive"]]
    weight = plain["users"].to_numpy(dtype=np.float32)
    codes = plain["artist_id"].to_numpy()
    total = np.zeros((tracks["artist_id"].max() + 1, vectors.shape[1]), np.float32)
    np.add.at(total, codes, vectors[plain.index.to_numpy()] * weight[:, None])
    reach = plain.groupby("artist_id")["users"].sum().sort_values(ascending=False)
    top = reach.index[:MAP_SIZE].to_numpy()
    unit = total[top] / np.linalg.norm(total[top], axis=1, keepdims=True)
    xy = umap.UMAP(n_neighbors=30, min_dist=0.5, spread=1.5, metric="cosine", random_state=7).fit_transform(unit)
    low, high = np.percentile(xy, [1, 99], axis=0)
    xy = np.clip((xy - low) / (high - low), -0.04, 1.04)
    names = artist_names(plain)
    near = np.argsort(-(unit @ unit.T), axis=1)[:, 1:9]
    return pd.DataFrame({"artist_id": top, "artist": names.loc[top].to_numpy(), "reach": reach.loc[top].to_numpy(),
                         "x": xy[:, 0].astype("float32"), "y": xy[:, 1].astype("float32"), "near": list(top[near])})


def main(work: str) -> None:
    matrix, catalog = load_matrix(work)
    print("matrice", matrix.shape, matrix.nnz, flush=True)
    tracks = pd.read_parquet(f"{work}/tracks.parquet").set_index("track").loc[catalog]
    tempo = pd.read_parquet(f"{work}/tempo.parquet").set_index("track")["bpm"]
    tracks["bpm"] = tempo.reindex(catalog).to_numpy()
    tracks = tracks.reset_index(drop=True)
    tracks["users"] = np.asarray(matrix.sum(0)).ravel().astype(int)
    tracks["artist_id"] = pd.factorize(tracks["artist_mbid"].fillna(tracks["artist"]))[0]
    index, score, common = neighbors(matrix, tracks["artist_id"].to_numpy())
    print("voisins calculés", (index >= 0).sum(1).mean(), flush=True)
    tracks["festive"] = festive(tracks, index)
    print("chants de fêtes", int(tracks["festive"].sum()), flush=True)
    artists = artist_map(matrix, tracks)
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    keep = ["mbid", "title", "artist", "artist_id", "users", "bpm", "festive"]
    tracks = tracks[[c for c in keep if c in tracks]]
    tracks["bpm"] = tracks["bpm"].astype("float32")
    tracks.to_parquet(out / "tracks.parquet", compression="zstd")
    artists.to_parquet(out / "artists.parquet", compression="zstd")
    np.savez_compressed(out / "neighbors.npz", index=index, score=score.astype(np.float16), common=common)
    meta = {"listeners": matrix.shape[0], "links": int(matrix.nnz), "tracks": len(tracks),
            "artists": int(tracks["artist_id"].nunique()), "min_users": MIN_TOP, "min_common": MIN_COMMON}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main(*sys.argv[1:])
