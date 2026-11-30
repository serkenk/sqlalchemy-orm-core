import numpy as np


def _validate_vectors(
    vec_a: list[float], vec_b: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Converts input float lists to 1D NumPy arrays
    and validates matching dimensions."""
    if not vec_a or not vec_b:
        raise ValueError("Input vectors must not be empty.")
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimensions must match: got {len(vec_a)} and {len(vec_b)}."
        )
    return np.asarray(vec_a, dtype=np.float64), np.asarray(vec_b, dtype=np.float64)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes cosine similarity between two equal-length vectors in [-1.0, 1.0]."""
    arr_a, arr_b = _validate_vectors(vec_a, vec_b)
    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(arr_a, arr_b) / (norm_a * norm_b))


def dot_product(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes the inner (dot) product of two equal-length vectors."""
    arr_a, arr_b = _validate_vectors(vec_a, vec_b)
    return float(np.dot(arr_a, arr_b))


def euclidean_distance(vec_a: list[float], vec_b: list[float]) -> float:
    """Computes the L2 (Euclidean) distance between two equal-length vectors."""
    arr_a, arr_b = _validate_vectors(vec_a, vec_b)
    return float(np.linalg.norm(arr_a - arr_b))
