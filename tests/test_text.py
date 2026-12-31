from sidetrack.text import base_title, fold, is_alternate


def test_fold_ignores_accents_case_and_punctuation():
    assert fold("Beyoncé") == fold("BEYONCE") == "beyonce"
    assert fold("a‐ha") == fold("a-ha")
    assert fold("A$AP Rocky") == "asap rocky"


def test_same_recording_is_grouped():
    for title in ("Bohemian Rhapsody (Remastered 2011)", "Bohemian Rhapsody - 2011 Remaster"):
        assert base_title(title) == "Bohemian Rhapsody"
    assert base_title("Get Lucky (feat. Pharrell Williams)") == "Get Lucky"


def test_words_inside_a_title_are_kept():
    assert base_title("(I Can't Get No) Satisfaction") == "(I Can't Get No) Satisfaction"
    assert base_title("With or Without You") == "With or Without You"


def test_alternate_versions_are_detected_only_as_a_mention():
    assert is_alternate("Creep (Acoustic)") and is_alternate("Tchikita - Live")
    assert not is_alternate("Live Forever") and not is_alternate("Alive")
