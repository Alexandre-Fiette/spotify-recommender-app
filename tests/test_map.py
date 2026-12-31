def closest(cat, name):
    row = cat.artists[cat.artists["artist"] == name].iloc[0]
    return set(cat.artists.set_index("artist_id")["artist"].reindex(row["near"]))


def test_map_neighbors_make_sense(cat):
    """Évite de confondre position et identifiant d'artiste, une erreur déjà commise."""
    assert "Megadeth" in closest(cat, "Metallica")
    assert closest(cat, "Angèle") & {"Stromae", "Clara Luciani", "Pomme", "Hoshi", "Videoclub", "Orelsan", "Indila"}
