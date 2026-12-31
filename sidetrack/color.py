"""Une couleur par titre, tirée de la place de son artiste sur la carte : couleurs proches, publics proches."""
from __future__ import annotations

import numpy as np

from .catalog import Catalog


def to_hex(hue: np.ndarray, light=0.8, chroma=0.12) -> np.ndarray:
    """Teintes (radians) de clarté égale, pour que le texte foncé reste lisible sur toutes (espace OKLCH)."""
    a, b = chroma * np.cos(hue), chroma * np.sin(hue)
    l_, m_, s_ = ((light + p * a + q * b) ** 3 for p, q in ((.3963377774, .2158037573), (-.1055613458, -.0638541728), (-.0894841775, -1.291485548)))
    rgb = np.stack([4.0767416621 * l_ - 3.3077115913 * m_ + .2309699292 * s_, -1.2684380046 * l_ + 2.6097574011 * m_ - .3413193965 * s_,
                    -.0041960863 * l_ - .7034186147 * m_ + 1.707614701 * s_], axis=-1).clip(0, 1)
    rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.array(["#%02X%02X%02X" % tuple(c) for c in (rgb * 255).round().astype(int)])


def of_artists(artists) -> np.ndarray:
    x, y = artists["x"].to_numpy(), artists["y"].to_numpy()
    return to_hex(np.arctan2(y - np.median(y), x - np.median(x)))


def of_tracks(cat: Catalog) -> np.ndarray:
    """Un artiste absent de la carte prend la couleur du voisin le plus proche qui y figure."""
    known = dict(zip(cat.artists["artist_id"], of_artists(cat.artists)))
    own = cat.tracks["artist_id"].map(known).to_numpy(dtype=object)
    result = own.copy()
    for i in np.flatnonzero(cat.tracks["artist_id"].map(known).isna()):
        result[i] = next((own[j] for j in cat.neighbors[i] if j >= 0 and isinstance(own[j], str)), "#B5ABC6")
    return result
