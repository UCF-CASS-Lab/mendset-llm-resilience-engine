import json

import pytest

from harness.drill.rank_memory import benchmark


class Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_lines(self, chunk_size):
        for chunk in self.chunks:
            yield b"data: " + json.dumps({"output_ids": chunk}).encode()
        yield b"data: [DONE]"


def test_stream_counts_new_tokens_and_preserves_prefix(monkeypatch):
    monkeypatch.setattr(benchmark.requests, "post", lambda *a, **kw: Stream([[8], [8], [8, 9]]))
    delivered = []
    row = benchmark.measure("http://localhost", [7], 2, delivered.append)
    assert delivered == [1, 2] and row["tokens"] == 2
    assert row["elapsed_s"] >= row["ttft_s"] >= 0


@pytest.mark.parametrize("chunks", [[[8], [9, 8]], [[8]]])
def test_incomplete_or_rewritten_output_fails(monkeypatch, chunks):
    monkeypatch.setattr(benchmark.requests, "post", lambda *a, **kw: Stream(chunks))
    with pytest.raises((ValueError, RuntimeError)):
        benchmark.measure("http://localhost", [7], 2)
