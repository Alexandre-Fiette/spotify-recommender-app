# Sidetrack

Pars d'un titre que tu aimes, prends la voie d'à côté. Sidetrack recommande des morceaux à partir d'écoutes réelles, et explique chaque proposition en une phrase.

**[Ouvrir l'application](https://spotify-recommender-app-wxoz8el82yatut4d8cridg.streamlit.app/)**

![Accueil sur ordinateur](docs/accueil.png)
![Découvrir, fiche d'un titre, carte, trajet et méthode sur téléphone](docs/telephone.png)

## Ce qu'on peut faire

- **Découvrir** : un titre au centre, huit titres proches autour. On touche une bulle pour voir combien de personnes écoutent les deux. On peut combiner plusieurs titres, retirer l'artiste de départ, demander des titres moins connus ou tirer au hasard.
- **Carte** : 3 000 artistes, placés et colorés selon le public qu'ils partagent.
- **Trajet** : relier deux titres très différents en huit titres au plus, avec le nombre d'auditeurs communs à chaque étape.
- **Méthode** : comprendre le calcul, ses résultats et ses limites.

## Méthode

Deux titres sont voisins quand ils partagent plus d'auditeurs que leur popularité ne le laisse attendre. Le calcul (similarité cosinus pondérée entre titres) réduit le poids des tubes, des très gros auditeurs et des liens fondés sur peu de monde. Il est fait à l'avance sur 53 000 auditeurs et 59 700 titres ; l'app ne lit que le résultat.

## Résultats

Le modèle apprend sur les écoutes d'avant le 26 décembre 2026. Il est testé sur les cinq jours suivants, avec 1 500 personnes qui n'ont servi à aucun réglage. À partir d'un titre, il en propose dix.

| Méthode | Listes avec au moins un titre écouté ensuite | NDCG@10 | Part de tubes | Catalogue couvert |
|---|---|---|---|---|
| Hybride | 19,6 % | 0,0370 | 42 % | 18 % |
| Représentations apprises | 19,5 % | 0,0360 | 40 % | 15 % |
| Voisins, avec plus de tubes | 18,4 % | 0,0349 | 37 % | 24 % |
| **Voisins par écoutes (retenue)** | **15,4 %** | **0,0301** | **20 %** | **33 %** |
| Même artiste, puis popularité | 9,4 % | 0,0201 | 87 % | 8 % |
| Popularité | 4,2 % | 0,0081 | 100 % | 0,1 % |
| Hasard | 0,4 % | 0,0004 | 1 % | 60 % |

Un « tube » est l'un des 500 titres les plus écoutés. Les méthodes plus complexes devinent un peu plus juste, surtout en proposant plus de tubes. La méthode retenue perd 0,0048 de NDCG par rapport au même calcul avec plus de tubes (intervalle de 0,0037 à 0,0062), mais propose des titres moins attendus et s'explique en une phrase. Le poids des tubes a été réglé sur une autre moitié des auditeurs et une période plus ancienne.

## Limites

- Les auditeurs de ListenBrainz écoutent surtout du rock, de l'indé et de l'électro. Le rap français est moins bien servi.
- Une découverte réussie mais jamais écoutée pendant le test compte comme une erreur.
- Les écoutes récentes datent de décembre 2026. Les chants de Noël sont donc écartés par défaut.
- L'app ne connaît pas l'ambiance d'un titre : aucune donnée libre assez fiable ne la donne.

## Lancer l'app

Python 3.12 ou plus récent.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Tests : `pip install -r requirements-dev.txt`, puis `ruff check .` et `pytest`.

## Organisation

| Dossier | Contenu |
|---|---|
| `sidetrack/` | données, recherche, recommandation, et `ui/` pour l'interface |
| `data/` | fichiers calculés à l'avance, sans aucune donnée par personne |
| `pipeline/` | préparation des données et évaluation |
| `tests/` | tests automatiques, lancés sur GitHub à chaque envoi |

## Sources

[ListenBrainz](https://listenbrainz.org), [MusicBrainz](https://musicbrainz.org) et [AcousticBrainz](https://acousticbrainz.org), sous licence CC0. Polices Bricolage Grotesque et Instrument Sans, sous licence OFL. Projet indépendant, sans lien avec Spotify, Deezer ou YouTube.
