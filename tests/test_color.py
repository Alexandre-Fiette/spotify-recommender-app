from sidetrack import color
from sidetrack.ui.parts import odds, short


def test_every_track_has_a_color(cat):
    colors = color.of_tracks(cat)
    assert len(colors) == len(cat) and all(len(c) == 7 and c[0] == "#" for c in colors)


def test_people_counts():
    assert odds(0.39) == (8, 20) and odds(0.02) == (1, 50) and odds(1) == (20, 20)
    assert odds(0.0001)[1] == 200


def test_short_titles():
    assert short("Lose Yourself to Dance feat. X", 40) == "Lose Yourself to Dance"
    assert short("(I Can’t Get No) Satisfaction", 40).startswith("(I")
    assert len(short("a" * 60, 20)) == 20
