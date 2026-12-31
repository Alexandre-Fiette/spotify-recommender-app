"""Recommandations, explications et parcours, à partir des voisins calculés à l'avance."""
from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

import numpy as np

from .catalog import Catalog
from .text import fold


@dataclass(frozen=True)
class Recommendation:
    track: int
    score: float
    because: int  # le titre de départ qui explique le mieux ce choix
    share: float  # part des auditeurs de ce titre qui écoutent aussi la recommandation
    lift: float  # combien de fois plus souvent que la moyenne des auditeurs


GUESTS = re.compile(r"\s+(?:feat\.?|ft\.?|featuring|with|vs\.?|x|&|and|et)\s+|\s*[,;/]\s+", re.IGNORECASE)


def lead_artist(cat: Catalog, track: int) -> str:
    """Nom de l'artiste principal, sans ses invités : le crédit le plus court parmi ses titres."""
    same = cat.tracks.loc[cat.tracks["artist_id"] == cat.tracks.at[track, "artist_id"], "artist"]
    return min(same, key=lambda name: (len(name), name))


def _by_same_artist(cat: Catalog, seeds: list[int]):
    """Reconnaît les titres des artistes de départ, y compris ceux où ils sont seulement invités."""
    ids = set(cat.tracks.loc[seeds, "artist_id"])
    names = {fold(lead_artist(cat, s)) for s in seeds}
    artist_id, artist = cat.tracks["artist_id"], cat.tracks["artist"]
    return lambda t: artist_id[t] in ids or any(fold(part) in names for part in GUESTS.split(artist[t]))


def recommend(cat: Catalog, seeds: list[int], n=10, discovery=0.0, per_artist=2, other_artists=False) -> list[Recommendation]:
    """`discovery` va de 0 (les plus proches) à 1 (les moins connus). `other_artists` retire les artistes de départ."""
    seeds = [s for s in dict.fromkeys(seeds) if 0 <= s < len(cat)]
    total: dict[int, float] = {}
    for seed in seeds:
        for track, score in zip(cat.neighbors[seed], cat.scores[seed]):
            if track >= 0 and track not in seeds:
                total[int(track)] = total.get(int(track), 0.0) + float(score)
    if not total:
        return []
    users = cat.tracks["users"].to_numpy(dtype=float)
    artists = cat.tracks["artist_id"].to_numpy()
    festive = cat.tracks["festive"].to_numpy()
    if not festive[seeds].any():  # pas de chants de Noël, sauf si on part de l'un d'eux
        total = {t: v for t, v in total.items() if not festive[t]}
    if other_artists:
        same = _by_same_artist(cat, seeds)
        total = {t: v for t, v in total.items() if not same(t)}
    ranked = sorted(total, key=lambda t: (-total[t] * users[t] ** (-0.8 * discovery), t))
    seen: dict = {}
    result = []
    for track in ranked:
        if seen.get(artists[track], 0) >= per_artist:
            continue
        seen[artists[track]] = seen.get(artists[track], 0) + 1
        result.append(_explain(cat, seeds, track, total[track], users))
        if len(result) == n:
            break
    return result


def _explain(cat, seeds, track, score, users) -> Recommendation:
    best = max(seeds, key=lambda s: _link(cat, s, track)[0])
    _, common = _link(cat, best, track)
    share = common / users[best]
    return Recommendation(track, score, best, share, share / (users[track] / cat.meta["listeners"]))


def _link(cat: Catalog, a: int, b: int) -> tuple[float, int]:
    spot = np.flatnonzero(cat.neighbors[a] == b)
    return (float(cat.scores[a][spot[0]]), int(cat.common[a][spot[0]])) if len(spot) else (0.0, 0)


def path(cat: Catalog, start: int, end: int, width=25) -> list[int]:
    """Chemin le plus naturel entre deux titres : chaque étape passe par l'un des `width` plus proches voisins.

    Le saut direct est interdit (un trajet sans étape n'apprend rien) et rester chez le même artiste coûte plus cher.
    """
    if start == end:
        return [start]
    artists = cat.tracks["artist_id"].to_numpy()
    festive = cat.tracks["festive"].to_numpy()
    dist, before, done = {start: 0.0}, {}, set()
    heap = [(0.0, start)]
    while heap:
        d, node = heapq.heappop(heap)
        if node in done:
            continue
        if node == end:
            steps = [end]
            while steps[-1] != start:
                steps.append(before[steps[-1]])
            return steps[::-1]
        done.add(node)
        for rank, nxt in enumerate(cat.neighbors[node][:width]):
            nxt = int(nxt)
            if nxt < 0 or nxt in done or (node == start and nxt == end) or (festive[nxt] and nxt != end):
                continue
            cost = d + 0.4 + 4 * rank / width + 1.5 * (artists[nxt] == artists[node])
            if cost < dist.get(nxt, np.inf):
                dist[nxt], before[nxt] = cost, node
                heapq.heappush(heap, (cost, nxt))
    return []
