"""Recherche tolérante : accents, fautes de frappe, artiste exact d'abord, puis popularité."""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from .text import fold


class SearchIndex:
    def __init__(self, tracks: pd.DataFrame):
        self.titles = tracks["title"].map(fold).to_numpy(dtype=object)
        self.artists = tracks["artist"].map(fold).to_numpy(dtype=object)
        self.full = np.array([f" {t} {a} " for t, a in zip(self.titles, self.artists)], dtype=object)
        self.users = tracks["users"].to_numpy(dtype=float)
        self.artist_names = list(dict.fromkeys(self.artists))
        self._pop = np.log1p(self.users) / np.log1p(self.users.max())

    def search(self, query: str, limit: int = 12) -> list[int]:
        """Positions des meilleurs titres. Liste vide si rien ne ressemble à la demande."""
        words = fold(query)
        if not words:
            return []
        scores = self._exact(words)
        if not (scores > 0).any():
            scores = self._fuzzy(words)
        found = np.flatnonzero(scores > 0)
        order = found[np.argsort(-(scores[found] + self._pop[found]), kind="stable")]
        return [int(i) for i in order[:limit]]

    def _exact(self, words: str) -> np.ndarray:
        scores = np.zeros(len(self.full))
        tokens = words.split()
        # Chaque mot doit commencer un mot du titre ou de l'artiste : « jul » ne trouve pas « angulo ».
        match = np.ones(len(self.full), dtype=bool)
        for token in tokens:
            match &= np.fromiter((f" {token}" in text for text in self.full), bool, len(self.full))
        scores[match] = 1
        whole = f" {words} "
        for i in np.flatnonzero(match):
            artist, title = self.artists[i], self.titles[i]
            if artist == words:
                scores[i] = 8
            elif title == words:
                scores[i] = 7.5
            elif self.full[i].strip() == words or f"{artist} {title}" == words:
                scores[i] = 9
            elif artist.startswith(words + " "):
                scores[i] = 5
            elif whole in f" {artist} ":
                scores[i] = 4
            elif whole in self.full[i]:
                scores[i] = 3
        return scores

    def _fuzzy(self, words: str) -> np.ndarray:
        scores = np.zeros(len(self.full))
        if len(words) < 3:
            return scores
        close = process.extract(words, self.artist_names, scorer=fuzz.ratio, score_cutoff=78, limit=3)
        for name, score, _ in close:
            scores[self.artists == name] = 2 + score / 50
        if not close:
            for target in (self.titles, self.full):
                for _, score, i in process.extract(words, target, scorer=fuzz.token_sort_ratio, score_cutoff=78, limit=30):
                    scores[i] = max(scores[i], 1 + score / 50)
        return scores
