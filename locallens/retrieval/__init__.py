"""Retrieval models. Each exposes ``search(query, k) -> list[tuple[int, float]]``
returning (passage index, score) pairs sorted by descending score."""
