"""Étape 3 : compare les méthodes sans fuite de données.

Protocole : on coupe le temps en deux. Avant la date de coupure, le modèle apprend. Après, on regarde
quels titres chaque auditeur a découverts pour la première fois. On part d'un titre qu'il venait de
découvrir avant la coupure, on demande 10 titres, et on compte ceux qu'il a vraiment découverts ensuite.
Les titres qu'il connaissait déjà sont retirés pour toutes les méthodes.

Usage : python pipeline/evaluate.py dossier_travail
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline import methods as M  # noqa: E402

K, MIN_USERS, CAP = 10, 40, 6000


def load(work, cut, end, fold):
    con = duckdb.connect()
    con.execute("set memory_limit='6GB'")
    con.execute("set threads=2")
    con.execute("set preserve_insertion_order=false")
    con.execute(f"set temp_directory='{work}/tmp'")
    plays = f"read_parquet('{work}/plays.parquet')"
    train = con.sql(
        f"""select user_id, track, first_listen from {plays} where first_listen < '{cut}'
            qualify row_number() over (partition by user_id order by first_listen desc) <= {CAP}"""
    ).df()
    half = f"hash(user_id) % 2 = {fold}"
    known = con.sql(f"select user_id, track from {plays} where first_listen < '{cut}' and {half}").df()
    test = con.sql(
        f"select user_id, track from {plays} where first_listen >= '{cut}' and first_listen < '{end}' and {half}"
    ).df()
    return train, known, test


def prepare(work, cut, end, fold, seeds_per_user=3, max_users=4000, seed=0, only=None):
    """`fold` sépare les auditeurs en deux moitiés : une pour régler les méthodes, une pour le résultat final."""
    train, known, test = load(work, cut, end, fold)
    tracks = pd.read_parquet(f"{work}/tracks.parquet").set_index("track")
    pop = train.groupby("track").size()
    catalog = np.sort(pop[pop >= MIN_USERS].index.to_numpy())
    if only is not None:
        catalog = np.intersect1d(catalog, only)
    pos = pd.Series(np.arange(len(catalog)), index=catalog)
    train = train[train["track"].isin(pos.index)]
    users = np.sort(train["user_id"].unique())
    upos = pd.Series(np.arange(len(users)), index=users)
    matrix = sp.csr_matrix(
        (np.ones(len(train), np.float32), (upos[train["user_id"]].to_numpy(), pos[train["track"]].to_numpy())),
        shape=(len(users), len(catalog)),
    )
    artists = pd.factorize(tracks.loc[catalog, "artist_mbid"].fillna("?"))[0]
    test = test[test["track"].isin(pos.index)]
    size = test.groupby("user_id").size()
    eligible = np.intersect1d(size[size >= 5].index.to_numpy(), users)
    rng = np.random.default_rng(seed)
    eligible = rng.permutation(eligible)[:max_users]
    known = known[known["user_id"].isin(eligible) & known["track"].isin(pos.index)]
    known_by = {u: pos[g].to_numpy() for u, g in known.groupby("user_id")["track"]}
    test_by = {u: set(pos[g].to_numpy()) for u, g in test[test["user_id"].isin(eligible)].groupby("user_id")["track"]}
    recent = train[train["user_id"].isin(eligible)].sort_values("first_listen", ascending=False)
    queries = []
    for u, g in recent.groupby("user_id", sort=False)["track"]:
        last = pos[g.head(50)].to_numpy()
        for item in rng.permutation(last)[:seeds_per_user]:
            queries.append((u, int(item)))
    return dict(matrix=matrix, artists=artists, catalog=catalog, queries=queries, known=known_by, test=test_by, rng=rng)


def measure(recs, data, pop, n_users):
    disc = 1 / np.log2(np.arange(2, K + 2))
    famous = np.zeros(len(pop) + 1, bool)  # la dernière case sert aux places vides (-1)
    famous[np.argsort(-pop)[:500]] = True
    rows, artists = [], data["artists"]
    for (u, _), rec in zip(data["queries"], recs):
        rec = rec[rec >= 0]
        target = data["test"][u]
        hit = np.array([r in target for r in rec], float)
        ideal = disc[: min(K, len(target))].sum()
        rows.append((u, hit.sum() / K, hit.sum() / len(target), (hit * disc[: len(hit)]).sum() / ideal, float(hit.any()),
                     np.mean(-np.log2(pop[rec] / n_users)) if len(rec) else np.nan, len(set(artists[rec])) / K))
    names = ["precision", "recall", "ndcg", "hit", "novelty", "artists"]
    frame = pd.DataFrame(rows, columns=["user", *names]).groupby("user").mean()
    out = {n: float(frame[n].mean()) for n in names}
    boot = np.random.default_rng(1)
    values = frame["ndcg"].to_numpy()
    means = [values[boot.integers(0, len(values), len(values))].mean() for _ in range(500)]
    out["ndcg_low"], out["ndcg_high"] = map(float, np.quantile(means, [0.025, 0.975]))
    out["coverage"] = float(len(np.unique(recs[recs >= 0])) / len(pop))
    out["famous"] = float(famous[recs[recs >= 0]].mean())  # part des 500 titres les plus écoutés
    out["users"] = len(frame)
    return out, frame


def run(data, configs, batch=256, dims=(128,)):
    matrix, artists = data["matrix"], data["artists"]
    weights = M.user_weights(matrix)
    pop = np.asarray(matrix.sum(0)).ravel()
    wpop = np.asarray(matrix.T @ weights).ravel()
    vectors = {d: M.embed(matrix, weights, d) for d in dims}
    items = np.array([q[1] for q in data["queries"]])
    recs = {name: [] for name in configs}
    rng = np.random.default_rng(0)
    for start in range(0, len(items), batch):
        idx = items[start:start + batch]
        blocked = [np.append(data["known"][u], i) for u, i in data["queries"][start:start + batch]]
        common = M.cooccurrence(matrix, weights, idx)
        for name, f in configs.items():
            recs[name].append(M.pick(f(common, wpop, pop, idx, vectors, artists, rng), artists, blocked, K))
    return {n: measure(np.vstack(r), data, pop, matrix.shape[0]) for n, r in recs.items()}


def cos(shrink, alpha):
    return lambda common, wpop, pop, idx, vec, artists, rng: M.cosine_scores(common, wpop, idx, shrink, alpha)


def svd(dim, boost=0.0):
    return lambda common, wpop, pop, idx, vec, artists, rng: vec[dim][idx] @ vec[dim].T * np.power(pop, boost)[None, :]


def hybrid(shrink, alpha, dim, boost):
    return lambda *a: M.rank_fusion(cos(shrink, alpha)(*a), svd(dim, boost)(*a))


BASE = {
    "Hasard": lambda common, wpop, pop, idx, vec, artists, rng: rng.random(common.shape, dtype=np.float32),
    "Popularité": lambda common, wpop, pop, idx, vec, artists, rng: np.tile(pop.astype(np.float32), (len(idx), 1)),
    "Même artiste, puis popularité": lambda common, wpop, pop, idx, vec, artists, rng:
        (artists[idx][:, None] == artists[None, :]) * 1e6 + pop[None, :].astype(np.float32),
}

VALIDATION = ("2026-12-23", "2026-12-26", 0)
TEST = ("2026-12-26", "2026-12-31", 1)


def show(results):
    for name, (m, _) in sorted(results.items(), key=lambda x: -x[1][0]["ndcg"]):
        print(f"{name:32s}", {k: round(v, 4) for k, v in m.items()}, flush=True)


def audio(work, catalog):
    """Son seul : tempo, dansabilité et densité rythmique, centrés et réduits."""
    f = pd.read_parquet(f"{work}/tempo.parquet").set_index("track").loc[catalog]
    x = np.column_stack([np.log2(f["raw_bpm"]), f["danceability"], f["onset"]])
    x = ((x - x.mean(0)) / x.std(0)).astype(np.float32)
    return lambda common, wpop, pop, idx, vec, artists, rng: -((x[idx][:, None, :] - x[None, :, :]) ** 2).sum(2)


CHOSEN = {"Voisins par écoutes (retenue)": cos(30, 0.6)}
OTHERS = {"Voisins, avec plus de tubes": cos(10, 0.3), "Représentations apprises": svd(256, 0.4), "Hybride": hybrid(10, 0.2, 256, 0.4)}

if __name__ == "__main__":
    work, mode = sys.argv[1], sys.argv[2]
    if mode == "validation":  # réglage des méthodes, sur la première moitié des auditeurs
        data = prepare(work, *VALIDATION, max_users=1200)
        configs = {f"cos s={s} a={a}": cos(s, a) for s in (0, 2, 10, 30) for a in (0.2, 0.3, 0.4, 0.5)}
        configs |= {f"svd {d} b={b}": svd(d, b) for d in (64, 256) for b in (0.1, 0.2, 0.3, 0.4)}
        configs |= {f"hybride a={a} b={b}": hybrid(10, a, 256, b) for a in (0.2, 0.3) for b in (0.3, 0.4)}
        dims = (64, 256)
    elif mode == "tubes":  # poids des tubes : combien de justesse perd-on pour proposer des titres moins évidents ?
        data = prepare(work, *VALIDATION, max_users=1200)
        configs = {f"cos s={s} a={a}": cos(s, a) for s in (10, 30) for a in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9)}
        dims = ()
    else:  # résultat final, sur l'autre moitié et une période jamais vue
        only = pd.read_parquet(f"{work}/tempo.parquet")["track"].to_numpy() if mode == "audio" else None
        data = prepare(work, *TEST, max_users=1500 if only is None else 700, only=only)
        configs, dims = BASE | OTHERS | CHOSEN, (256,)
        if only is not None:
            configs["Son seul"] = audio(work, data["catalog"])
    print(mode, data["matrix"].shape, data["matrix"].nnz, len(data["queries"]), flush=True)
    results = run(data, configs, dims=dims)
    show(results)
    json.dump({n: m for n, (m, _) in results.items()}, open(f"{work}/{mode}.json", "w"), indent=1, ensure_ascii=False)
    if mode == "test":
        chosen = results["Voisins par écoutes (retenue)"][1]["ndcg"]
        for name in ("Hybride", "Voisins, avec plus de tubes", "Représentations apprises", "Même artiste, puis popularité"):
            gap = (chosen - results[name][1]["ndcg"]).to_numpy()
            rng = np.random.default_rng(2)
            boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(1000)]
            print("écart NDCG avec", name, gap.mean().round(4), np.quantile(boot, [0.025, 0.975]).round(4))
