"""The clef-flash cache key must not change by accident

outputs/llm_cache.jsonl holds the answers already paid for in labelling time, found by
this key. If QUESTION, MODEL or normalise() change, every text is asked again. When that
is deliberate (see "Changing the question" in clef_labelling.md), update KNOWN_KEY.
"""

from llm_label import MODEL, cache_key

HOST = "local:Clef-Flash-Q4_K_M.gguf"
# the key for "erection of dwellinghouse" in the cache made for models/housebuilding_clef2025
KNOWN_KEY = "26b729fd3872876632b8c6f909baada45f6f0a284edabadaa6a1179ac88cd724"


def test_cache_key_unchanged():
    assert cache_key(MODEL, HOST, "erection of dwellinghouse") == KNOWN_KEY


def test_cache_key_ignores_case_and_spacing():
    assert cache_key(MODEL, HOST, "  Erection of\n dwellinghouse ") == KNOWN_KEY
