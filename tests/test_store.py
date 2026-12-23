import numpy as np
import pytest

from semantic_cache.store import SemanticCache

VECTORS = {"card lost": [1.0, 0.0], "lost my card": [0.99, 0.141], "exchange rate": [0.0, 1.0]}


def fake_embed(texts):
    return np.array([VECTORS[text] for text in texts], dtype=np.float32)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "cache.sqlite"


def test_similar_prompt_hits_and_different_one_misses(path):
    cache = SemanticCache(path, 0.95, fake_embed)
    cache.put("card lost", "Freeze it in the app.", 0.002, "v1")
    assert cache.get("lost my card", "v1").answer == "Freeze it in the app."
    assert cache.get("exchange rate", "v1") is None


def test_scopes_do_not_share_answers(path):
    cache = SemanticCache(path, 0.95, fake_embed)
    cache.put("card lost", "Old answer", 0.002, "v1")
    assert cache.get("card lost", "v2") is None


def test_answers_survive_a_restart(path):
    SemanticCache(path, 0.95, fake_embed).put("card lost", "Freeze it.", 0.002, "v1")
    assert SemanticCache(path, 0.95, fake_embed).get("card lost", "v1").answer == "Freeze it."


def test_stats_add_up_the_cost_of_avoided_calls(path):
    cache = SemanticCache(path, 0.95, fake_embed)
    cache.put("card lost", "Freeze it.", 0.002, "v1")
    for prompt in ("card lost", "lost my card", "exchange rate"):
        cache.get(prompt, "v1")
    stats = cache.stats()
    assert (stats.requests, stats.hits) == (3, 2)
    assert stats.dollars_saved == pytest.approx(0.004)
