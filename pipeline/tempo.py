"""Prépare les descripteurs sonores d'AcousticBrainz (CC0) : médiane de toutes les analyses d'un titre.

Usage : python pipeline/tempo.py rhythm.csv dossier_travail
Le tempo est gardé si les analyses concordent (écart entre quartiles inférieur à 4 %).
"""
import sys

import duckdb


def main(csv: str, work: str) -> None:
    con = duckdb.connect()
    con.execute("set memory_limit='7GB'")
    con.execute(f"set temp_directory='{work}/tmp'")
    con.execute("set max_temp_directory_size='6GB'")
    con.execute(
        f"""create table raw as
            select v.track, a.bpm::float as bpm, a.danceability::float as danceability, a.onset_rate::float as onset
            from read_csv('{csv}', header=true, ignore_errors=true, null_padding=true) a
            join '{work}/versions.parquet' v on v.recording_mbid = a.mbid
            join '{work}/tracks.parquet' t on t.track = v.track
            where t.users >= 20 and a.bpm > 30"""
    )
    con.execute(
        f"""copy (select track, count(*) as analyses, median(bpm) as raw_bpm, median(danceability) as danceability,
                         median(onset) as onset,
                         case when quantile_cont(bpm, .75) / quantile_cont(bpm, .25) < 1.04 then median(bpm) end as bpm
                  from raw group by 1) to '{work}/tempo.parquet' (format parquet)"""
    )
    print(con.sql(f"select count(*), count(bpm) from '{work}/tempo.parquet'").fetchall())


if __name__ == "__main__":
    main(*sys.argv[1:3])
