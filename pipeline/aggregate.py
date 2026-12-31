"""Étape 1 : résume un fichier d'écoutes en une ligne par couple (auditeur, enregistrement).

Usage : python pipeline/aggregate.py "dossier/*.parquet" sortie.parquet
"""
import sys

import duckdb


def aggregate(source: str, target: str) -> None:
    con = duckdb.connect()
    con.execute("set memory_limit='7GB'")
    con.execute("set threads=3")
    con.execute(
        f"""copy (
            select user_id, recording_mbid,
                   any_value(recording_name) as title,
                   any_value(artist_name) as artist,
                   any_value(artist_credit_mbids[1]) as artist_mbid,
                   count(*) as listens,
                   min(listened_at) as first_listen,
                   max(listened_at) as last_listen
            from read_parquet('{source}')
            where recording_mbid is not null
              and listened_at >= '2005-01-01' and listened_at < '2027-01-01'
            group by 1, 2
        ) to '{target}' (format parquet)"""
    )
    print(target, con.sql(f"select count(*), count(distinct user_id), sum(listens) from '{target}'").fetchall())


if __name__ == "__main__":
    aggregate(sys.argv[1], sys.argv[2])
