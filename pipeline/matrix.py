"""Étape 2 : regroupe les versions d'un même titre et construit la table auditeur x titre.

Usage : python pipeline/matrix.py "agg/*.parquet" dossier_travail
"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sidetrack.text import base_title, fold, is_alternate  # noqa: E402

GENERIC = {"[unknown]", "various artists", "unknown artist", "[no artist]", "white noise"}


def build(source: str, work: str) -> None:
    con = duckdb.connect()
    con.execute("set memory_limit='7GB'")
    con.execute("set threads=3")
    con.execute(f"set temp_directory='{work}/tmp'")
    rec = con.sql(
        f"""select recording_mbid, any_value(title) as title, any_value(artist) as artist,
                   any_value(artist_mbid) as artist_mbid, count(distinct user_id) as users
            from read_parquet('{source}') group by 1 having count(distinct user_id) >= 2"""
    ).df()
    rec["base"] = rec["title"].map(base_title)
    rec = rec[~rec["base"].map(is_alternate)]
    rec = rec[~rec["artist"].str.lower().isin(GENERIC)]
    rec["norm"] = rec["base"].map(fold)
    rec = rec[rec["norm"].str.len() > 0].sort_values("users", ascending=False)
    rec["track"] = rec.groupby(["artist_mbid", "norm"], sort=False).ngroup()
    tracks = rec.groupby("track", sort=True).agg(
        mbid=("recording_mbid", "first"), title=("base", "first"), artist=("artist", "first"),
        artist_mbid=("artist_mbid", "first"), versions=("recording_mbid", "size"),
    ).reset_index()
    con.register("rec_map", rec[["recording_mbid", "track"]])
    con.execute(
        f"""copy (select user_id, track, sum(listens)::int as listens,
                         min(first_listen) as first_listen, max(last_listen) as last_listen
                  from read_parquet('{source}') join rec_map using (recording_mbid)
                  group by 1, 2) to '{work}/plays.parquet' (format parquet)"""
    )
    users = con.sql(f"select track, count(*) as users from '{work}/plays.parquet' group by 1").df()
    tracks = tracks.merge(users, on="track")
    tracks.to_parquet(f"{work}/tracks.parquet")
    rec[["recording_mbid", "track"]].to_parquet(f"{work}/versions.parquet")
    print("enregistrements", len(rec), "titres", len(tracks))
    for k in (5, 10, 20, 50):
        print(f"titres avec au moins {k} auditeurs :", int((tracks["users"] >= k).sum()))
    print("auditeurs", con.sql(f"select count(distinct user_id), count(*) from '{work}/plays.parquet'").fetchall())


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
