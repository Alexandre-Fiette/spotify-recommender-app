"""Normalisation des titres et des noms : une seule règle pour tout le projet."""
from __future__ import annotations

import re
import unicodedata

# Mentions qui désignent le même enregistrement ou presque : on les retire.
_SAME = re.compile(
    r"\b(remaster(ed)?|mono|stereo|single version|album version|radio edit|edit|"
    r"deluxe|bonus|explicit|clean|feat|ft|featuring|with|from|original mix|"
    r"original version|main version|version album|anniversary|soundtrack)\b",
    re.I,
)
# Mentions qui désignent une autre interprétation : on écarte ces versions.
_ALT = re.compile(
    r"\b(live|remix|acoustic|acoustique|demo|instrumental|karaoke|a cappella|"
    r"acapella|sped up|slowed|cover|rehearsal|outtake|commentary|mix|session|"
    r"unplugged|reprise|orchestral|interlude|skit)\b",
    re.I,
)
_BRACKETS = re.compile(r"\s*[\(\[]([^\)\]]*)[\)\]]")
_DASH = re.compile(r"\s+[-–—/]\s+(.+)$")


def fold(text: str) -> str:
    """Minuscules, sans accents ni ponctuation : « Beyoncé » devient « beyonce »."""
    text = re.sub(r"(?<=\w)!(?=\w)", "i", str(text)).replace("$", "s").replace("’", "'").replace("ø", "o").replace("Ø", "O")
    text = text.replace("œ", "oe").replace("æ", "ae").replace("ß", "ss")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = text.replace("&", " and ").replace("'", "")
    return re.sub(r"[^\w]+", " ", text).strip()


def base_title(title: str) -> str:
    """Titre sans les mentions de version équivalente (« Remastered 2011 », « feat. X »)."""
    title = str(title)

    def keep(match: re.Match) -> str:
        return "" if _SAME.search(match.group(1)) else match.group(0)

    title = _BRACKETS.sub(keep, title)
    dash = _DASH.search(title)
    if dash and _SAME.search(dash.group(1)) and not _ALT.search(dash.group(1)):
        title = title[: dash.start()]
    return title.strip() or str(title)


def is_alternate(title: str) -> bool:
    """Vrai pour un live, un remix, une démo : la mention est entre parenthèses ou après un tiret."""
    parts = _BRACKETS.findall(str(title))
    dash = _DASH.search(str(title))
    if dash:
        parts.append(dash.group(1))
    return any(_ALT.search(p) for p in parts)
