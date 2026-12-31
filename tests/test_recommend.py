import numpy as np
import pytest

from sidetrack.recommend import path, recommend


@pytest.fixture(scope="module")
def sample(cat):
    return [int(i) for i in np.random.default_rng(0).choice(len(cat), 300, replace=False)]


def test_no_duplicate_no_seed_and_artist_limit(cat, sample):
    for seed in sample:
        found = [r.track for r in recommend(cat, [seed])]
        assert seed not in found and len(set(found)) == len(found)
        assert cat.tracks.loc[found, "artist_id"].value_counts().max() <= 2 if found else True


def test_no_same_title_by_same_artist(cat, sample):
    for seed in sample:
        rows = cat.tracks.loc[[seed] + [r.track for r in recommend(cat, [seed])]]
        assert not rows.duplicated(["title", "artist"]).any()


def test_christmas_songs_only_when_asked(cat, index, sample):
    festive = cat.tracks["festive"]
    normal = [s for s in sample if not festive[s]]
    assert not any(festive[r.track] for s in normal for r in recommend(cat, [s]))
    last_christmas = index.search("last christmas wham", 1)
    assert sum(festive[r.track] for r in recommend(cat, last_christmas)) >= 8


def test_discovery_slider_lowers_popularity(cat, index):
    seed = index.search("billie jean", 1)
    users = [np.median([cat.tracks.at[r.track, "users"] for r in recommend(cat, seed, discovery=d)]) for d in (0, 1)]
    assert users[1] < users[0]


def test_explanations_are_consistent(cat, sample):
    for seed in sample[:100]:
        for r in recommend(cat, [seed]):
            assert r.because == seed and 0 < r.share <= 1


def test_several_seeds(cat, index):
    seeds = [index.search(q, 1)[0] for q in ("creep radiohead", "halo beyonce")]
    found = recommend(cat, seeds)
    assert len(found) == 10 and not {r.track for r in found} & set(seeds)


def test_path_links_neighbors(cat, index):
    start, end = index.search("papaoutai", 1)[0], index.search("enter sandman", 1)[0]
    steps = path(cat, start, end)
    assert steps[0] == start and steps[-1] == end and len(steps) >= 3
    assert all(b in cat.neighbors[a] for a, b in zip(steps, steps[1:]))
    assert path(cat, start, start) == [start]


def test_no_personal_data_and_minimum_audience(cat):
    assert not {"user_id", "user", "listener"} & set(cat.tracks.columns)
    assert cat.tracks["users"].min() >= cat.meta["min_users"]
    assert cat.common[cat.neighbors >= 0].min() >= cat.meta["min_common"]


def test_other_artists_only(cat, index, sample):
    for seed in sample[:150]:
        found = [r.track for r in recommend(cat, [seed], n=8, other_artists=True)]
        assert cat.tracks.at[seed, "artist_id"] not in set(cat.tracks.loc[found, "artist_id"])
    seed = index.search("starboy the weeknd", 1)[0]
    assert not cat.tracks.loc[[r.track for r in recommend(cat, [seed], n=30, other_artists=True)], "artist"].str.contains("Weeknd").any()


def test_paths_stay_short(cat, sample):
    known = [int(i) for i in cat.tracks[~cat.tracks["festive"]].nlargest(400, "users").index[::25]]
    for a, b in zip(known, known[1:]):
        steps = path(cat, a, b)
        assert 3 <= len(steps) <= 8 and len(set(steps)) == len(steps)
        assert all(y in cat.neighbors[x] for x, y in zip(steps, steps[1:]))
