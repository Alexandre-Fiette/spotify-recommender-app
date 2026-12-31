# Préparation des données

Ces scripts tournent une seule fois, hors de l'app. Ils lisent les exports publics de
[ListenBrainz](https://data.metabrainz.org/pub/musicbrainz/listenbrainz/) (licence CC0)
et n'écrivent dans `data/` que des résultats agrégés : aucune donnée par auditeur.

## Ordre

Dépendances : `pip install -r pipeline/requirements.txt`. Chaque script rappelle son usage en tête de fichier.

1. `aggregate.py` résume les exports en totaux par auditeur et par enregistrement.
2. `matrix.py` regroupe les versions d'un même titre.
3. `tempo.py` prépare le tempo venu d'AcousticBrainz.
4. `evaluate.py` compare les méthodes (`validation` pour régler, `test` et `audio` pour les chiffres publiés).
5. `export.py` écrit les fichiers lus par l'app.
