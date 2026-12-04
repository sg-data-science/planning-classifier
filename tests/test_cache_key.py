"""The clef-flash cache key must not change by accident

outputs/llm_cache.jsonl holds the answers already paid for in labelling time, found by
this key. If CLEF_QUESTION in config.py, MODEL or normalise() change, every text is
asked again.

When that is deliberate (see "Changing the question" in clef_labelling.md), this test
fails and its message gives the new key: copy it into KNOWN_KEY below.
"""

from llm_label import MODEL, cache_key

HOST = "local:Clef-Flash-Q4_K_M.gguf"
TEXT = "erection of dwellinghouse"
# the cache key of TEXT for the current CLEF_QUESTION
KNOWN_KEY = "26b729fd3872876632b8c6f909baada45f6f0a284edabadaa6a1179ac88cd724"


def test_cache_key_unchanged():
    key = cache_key(MODEL, HOST, TEXT)
    assert key == KNOWN_KEY, (
        "The clef-flash cache key has changed, so cached answers will not be reused "
        "and every proposal will be asked again. If you changed CLEF_QUESTION on "
        f'purpose, set KNOWN_KEY = "{key}" in tests/test_cache_key.py'
    )


def test_cache_key_ignores_case_and_spacing():
    assert cache_key(MODEL, HOST, "  Erection of\n dwellinghouse ") == cache_key(
        MODEL, HOST, TEXT
    )
