"""gravitax/gpu/pre_pipeline.py: the chunking of E2E_CALL_PIPELINE's forward call."""
from gravitax.gpu import pre_pipeline as PP


def test_chunk_bounds():
    assert PP.chunk_bounds(8, 4) == [(0, 2), (2, 4), (4, 6), (6, 8)]
    assert PP.chunk_bounds(8, 3) == [(0, 3), (3, 6), (6, 8)]
    assert PP.chunk_bounds(3, 8) == [(0, 1), (1, 2), (2, 3)] and PP.chunk_bounds(5, 1) == [(0, 5)]
