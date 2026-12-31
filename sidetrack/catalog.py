"""Chargement du catalogue préparé à l'avance par `pipeline/export.py`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Catalog:
    tracks: pd.DataFrame  # une ligne par titre, l'index est la position
    neighbors: np.ndarray  # positions des voisins, du plus proche au moins proche (-1 = vide)
    scores: np.ndarray  # proximité de chaque voisin
    common: np.ndarray  # nombre d'auditeurs communs avec chaque voisin
    artists: pd.DataFrame  # les artistes placés sur la carte
    meta: dict

    def __len__(self) -> int:
        return len(self.tracks)


def load(folder: Path = DATA) -> Catalog:
    import json

    tracks = pd.read_parquet(folder / "tracks.parquet")
    links = np.load(folder / "neighbors.npz")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return Catalog(tracks, links["index"], links["score"].astype(np.float32), links["common"],
                   pd.read_parquet(folder / "artists.parquet"), meta)
