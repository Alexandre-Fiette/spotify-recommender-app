"""Méthode : l'idée en images, le résultat, les limites. Le détail technique est rangé dans un volet."""
from __future__ import annotations

import json
from html import escape

import streamlit as st

from ..catalog import DATA
from ..recommend import recommend
from . import parts
from .style import CORAL

CHOSEN = "Voisins par écoutes (retenue)"
HITS = "Voisins, avec plus de tubes"


def pct(value: float, digits=0) -> str:
    return f"{value * 100:.{digits}f}".replace(".", ",") + " %"


def _idea(cat, index) -> str:
    """L'exemple « Halo » et « Umbrella », calculé sur les vraies données."""
    a, b = index.search("halo beyonce", 1)[0], index.search("umbrella rihanna", 1)[0]
    rec = next((r for r in recommend(cat, [a], n=20, per_artist=20) if r.track == b), None) or recommend(cat, [a], n=1)[0]
    one, two = cat.tracks.at[a, "title"], cat.tracks.loc[rec.track]
    title, color = escape(two["title"]), two["color"]
    lit, total = parts.odds(rec.share)
    rare, among = parts.odds(rec.share / rec.lift)
    return f"""<div class="duo" style="--c:{color}">
<div><div class="say">{total} personnes qui écoutent « {escape(one)} » :<br><b>{lit} écoutent aussi « {title} »</b></div>{parts.crowd(lit, total, color)}</div>
<div><div class="say">{among} personnes prises au hasard :<br><b>{rare} seule écoute « {title} »</b></div>{parts.crowd(rare, among, color)}</div>
</div>"""


def _score(test) -> str:
    rows = (("Au hasard", test["Hasard"], "#6E6290"), ("Les tubes du moment", test["Popularité"], "#8F83AD"), ("Sidetrack", test[CHOSEN], CORAL))
    return '<div class="score">' + "".join(
        f'<div style="--c:{color};--v:{v["hit"] * 400:.1f}%"><span>{name}</span><b>{pct(v["hit"]) if v["hit"] >= .01 else "moins de 1 %"}</b><s></s></div>'
        for name, v, color in rows) + "</div>"


def render(cat, index) -> None:
    m = cat.meta
    results = json.loads((DATA / "evaluation.json").read_text(encoding="utf-8"))
    test, sound = results["test"], results["audio"]
    best = test[CHOSEN]
    st.html('<div class="big">Sidetrack n’écoute pas la musique. Il regarde qui écoute quoi.</div>')
    st.html(_idea(cat, index))
    st.html('<p class="say">Les deux titres plaisent aux mêmes gens. Si tu aimes l’un, tu as de bonnes chances d’aimer l’autre.</p>')

    st.subheader("Est-ce que ça marche ?", anchor=False)
    st.write("À partir d’un titre écouté par une personne, on lui en devine dix. Combien de fois en écoute-t-elle au moins un dans les cinq jours ?")
    st.html(_score(test))

    st.subheader("Ce qu’il ne sait pas faire", anchor=False)
    st.markdown("""
- **Le rap français** est peu écouté dans ces données : il est moins bien servi.
- **Les titres très rares** n’y sont pas.
- **L’ambiance**, triste ou joyeuse, il ne la connaît pas.
""")
    with st.expander("Les détails, pour les curieux", icon=":material/science:"):
        st.markdown(f"""
**Le calcul.** Sidetrack compte les auditeurs communs à deux titres, parmi {parts.number(m["listeners"])} auditeurs, {parts.number(m["tracks"])} titres
et {parts.number(m["artists"])} artistes. Il réduit le poids des tubes que tout le monde écoute et ignore les liens fondés sur moins de
{m["min_common"]} personnes. Jamais plus de deux titres du même artiste par liste.

**Le test.** Le modèle apprend sur les écoutes d’avant le 26 décembre 2026. Il est testé sur les cinq jours suivants, avec
{parts.number(best["users"])} personnes jamais utilisées pour les réglages, à partir d’un seul titre. Seuls comptent les titres écoutés pour la
première fois dans nos données.

**Le choix.** Sidetrack pourrait viser plus juste en proposant plus de tubes : {pct(test[HITS]["hit"], 1)} de réussite, mais
{pct(test[HITS]["famous"])} de ses propositions seraient parmi les 500 titres les plus écoutés. Avec le réglage choisi, c’est
{pct(best["hit"], 1)} de réussite et {pct(best["famous"])} de tubes. Deviner un tube est facile, mais ce n’est pas une découverte.

**Et le son ?** Un second test compare avec le tempo et le rythme seuls : {pct(sound["Son seul"]["hit"], 1)} de réussite, contre
{pct(sound[CHOSEN]["hit"])} avec les auditeurs. Il n’utilise que trois mesures sonores : il ne prouve pas que le son est inutile.
""")
        rows = [{"Méthode": n, "Au moins un titre juste": pct(v["hit"], 1), "Titres justes sur 100 proposés": f"{v['precision'] * 100:.1f}".replace(".", ","),
                 "Part de tubes": pct(v["famous"]), "Part du catalogue proposée": pct(v["coverage"])}
                for n, v in sorted(test.items(), key=lambda x: -x[1]["hit"])]
        st.dataframe(rows, hide_index=True)
        st.markdown("Une belle découverte que la personne n’a pas écoutée pendant ces cinq jours compte comme une erreur.")
        st.markdown(f"""
**Les limites.**

- **Représenter tout le monde.** Les auditeurs de ListenBrainz aiment surtout le rock, l’indé et l’électro. Le rap français y est
  peu écouté, donc moins bien servi.
- **Connaître les titres rares.** Il faut au moins {m["min_users"]} auditeurs pour entrer au catalogue.
- **Oublier décembre.** Les écoutes récentes datent de la mi-décembre à la fin décembre 2026. Les chants de Noël sont écartés, sauf si tu pars de l’un d’eux.
- **Juger l’ambiance.** L’app ne sait pas si un titre est triste ou joyeux : aucune donnée libre assez fiable ne le dit.
- **Distinguer les versions.** Remasters et rééditions sont regroupés. Lives, remix et démos sont écartés quand leur titre l’indique.

**Les données.**

- Écoutes : [ListenBrainz](https://listenbrainz.org), exports publics, licence CC0. L’app ne contient que des totaux, aucune donnée par personne.
- Titres et artistes : [MusicBrainz](https://musicbrainz.org), licence CC0.
- Tempo : [AcousticBrainz](https://acousticbrainz.org), licence CC0, projet arrêté en 2022. Il ne sert qu’au test sur le son.

Spotify, Deezer et YouTube ne fournissent aucune donnée ici : l’app propose seulement un lien vers leur page de recherche.


**Les couleurs.** Chaque titre prend la couleur de la zone de son artiste sur la carte.
""")
