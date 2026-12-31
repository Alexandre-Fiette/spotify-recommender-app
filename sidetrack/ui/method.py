"""Méthode et données : comment ça marche, à quel point, et ce que l'app ne sait pas faire."""
from __future__ import annotations

import json

import plotly.graph_objects as go
import streamlit as st

from ..catalog import DATA
from . import parts
from .style import CORAL, INK


def pct(value: float, digits=0) -> str:
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


CHOSEN = "Voisins par écoutes (retenue)"


def render(cat, index) -> None:
    m = cat.meta
    results = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    test, sound = results["test"], results["audio"]
    st.header("Comment ça marche", anchor=False)
    st.markdown(f"""
Sidetrack compte les auditeurs que deux titres ont en commun. Si beaucoup de gens qui écoutent *Billie Jean* écoutent aussi
*Beat It*, les deux sont voisins. On corrige ensuite deux pièges : un tube écouté par tout le monde n’est pas forcément proche,
et un lien fondé sur très peu de gens est fragile. Il faut au moins {m["min_common"]} auditeurs communs, et jamais plus de deux
titres du même artiste par liste.
""")
    st.subheader("Est-ce que ça marche ?", anchor=False)
    best = test[CHOSEN]
    st.markdown(f"""
Le modèle apprend sur les écoutes d’avant le 26 décembre 2026. On prend ensuite **{parts.number(best["users"])} personnes** jamais
utilisées pour les réglages. À partir d’un seul titre qu’elles venaient d’écouter, le modèle en propose dix. On regarde si elles
en ont vraiment écouté un, pour la première fois dans nos données, dans les cinq jours suivants.
""")
    names = sorted(test, key=lambda n: test[n]["hit"])
    fig = go.Figure(go.Bar(
        x=[test[n]["hit"] * 100 for n in names], y=names, orientation="h", width=.55,
        marker=dict(color=[CORAL if n == CHOSEN else "#6E6290" for n in names], cornerradius=4),
        text=[f"{pct(test[n]['hit'])}" for n in names], textposition="outside", textfont=dict(color=INK, size=14), cliponaxis=False,
        hovertemplate="%{y} : %{x:.1f} %<extra></extra>"))
    fig.update_layout(height=330, margin=dict(l=0, r=36, t=8, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      xaxis=dict(visible=False, fixedrange=True), dragmode=False,
                      yaxis=dict(fixedrange=True, tickfont=dict(color=INK, size=13), automargin=True))
    st.markdown("**Part des listes qui contiennent au moins un titre écouté ensuite**")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key="eval")
    st.markdown(f"""
Les deux méthodes plus complexes font à peine mieux, ou pareil. La plus simple est gardée : elle s’explique en une phrase et
propose des titres plus variés ({pct(best["coverage"])} du catalogue recommandé pendant le test, contre
{pct(test["Hybride"]["coverage"])} pour l’hybride).

Un second test, limité aux titres dont on connaît le tempo et le rythme, compare avec **le son seul** : {pct(sound["Son seul"]["hit"], 1)}
de listes réussies, contre {pct(sound[CHOSEN]["hit"])} avec les écoutes. Ce test n’utilise que trois mesures sonores :
il ne prouve pas que le son est inutile, seulement que ces trois-là ne suffisent pas.
""")
    with st.expander("Toutes les mesures"):
        rows = [{"Méthode": n, "Au moins un succès": f"{pct(v['hit'], 1)}", "Precision@10": f"{pct(v['precision'], 2)}",
                 "Recall@10": f"{pct(v['recall'], 2)}", "NDCG@10": f"{v['ndcg']:.4f}",
                 "Intervalle NDCG": f"{v['ndcg_low']:.4f} à {v['ndcg_high']:.4f}", "Couverture": f"{pct(v['coverage'], 1)}",
                 "Nouveauté": f"{v['novelty']:.1f}"} for n, v in sorted(test.items(), key=lambda x: -x[1]["ndcg"])]
        st.dataframe(rows, hide_index=True)
        st.markdown("""
- **Precision, recall, NDCG** mesurent si on retrouve ce que la personne a écouté. Une belle découverte jamais écoutée compte comme une erreur.
- **Couverture** : la part du catalogue recommandée au moins une fois. Le hasard y est excellent, donc ce n’est pas une preuve de qualité.
- **Nouveauté** : plus le chiffre est haut, moins les titres sont connus. Peu connu ne veut pas dire pertinent.
""")
    st.subheader("Ce que l’app ne sait pas faire", anchor=False)
    st.markdown(f"""
- **Représenter tout le monde.** Les auditeurs de ListenBrainz aiment surtout le rock, l’indé et l’électro. Le rap français y est
  peu écouté, donc moins bien servi.
- **Connaître les titres rares.** Il faut au moins {m["min_users"]} auditeurs pour entrer au catalogue.
- **Oublier décembre.** Les écoutes récentes datent de la mi-décembre à la fin décembre 2026. Les chants de Noël sont écartés, sauf si tu pars de l’un d’eux.
- **Juger l’ambiance.** L’app ne sait pas si un titre est triste ou joyeux : aucune donnée libre assez fiable ne le dit.
- **Distinguer les versions.** Remasters et rééditions sont regroupés. Lives, remix et démos sont écartés quand leur titre l’indique.
""")
    st.subheader("D’où viennent les données", anchor=False)
    st.markdown("""
- Écoutes : [ListenBrainz](https://listenbrainz.org), exports publics, licence CC0. L’app ne contient que des totaux, aucune donnée par personne.
- Titres et artistes : [MusicBrainz](https://musicbrainz.org), licence CC0.
- Tempo : [AcousticBrainz](https://acousticbrainz.org), licence CC0, projet arrêté en 2022. Le tempo n’est affiché que si les analyses concordent.

Spotify, Deezer et YouTube ne fournissent aucune donnée ici : l’app propose seulement un lien vers leur page de recherche.
""")
