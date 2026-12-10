from target import chunk


def test_chunk_includes_trailing_shorter_chunk():
    assert chunk([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
