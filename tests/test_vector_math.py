import math

import pytest

from services.vector_math import cosine_similarity, dot_product, euclidean_distance


def test_cosine_similarity_orthogonal_and_identical() -> None:
    """Verifies identical vectors yield 1.0 and orthogonal vectors yield 0.0."""
    v1 = [1.0, 0.0, 0.0]
    v2 = [0.0, 1.0, 0.0]
    v3 = [-1.0, 0.0, 0.0]

    assert math.isclose(cosine_similarity(v1, v1), 1.0)
    assert math.isclose(cosine_similarity(v1, v2), 0.0)
    assert math.isclose(cosine_similarity(v1, v3), -1.0)


def test_cosine_similarity_zero_vector_returns_zero() -> None:
    """Verifies zero-norm vectors safely return 0.0 without ZeroDivisionError."""
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


def test_dot_product_and_euclidean_distance() -> None:
    """Verifies exact dot product and L2 Euclidean distance computations."""
    v1 = [1.0, 2.0, 3.0]
    v2 = [4.0, 5.0, 6.0]

    assert math.isclose(dot_product(v1, v2), 32.0)
    assert math.isclose(euclidean_distance([0.0, 0.0], [3.0, 4.0]), 5.0)


def test_vector_validation_errors() -> None:
    """Verifies empty or mismatched vector dimensions raise ValueError."""
    with pytest.raises(ValueError, match="must not be empty"):
        cosine_similarity([], [])

    with pytest.raises(ValueError, match="dimensions must match"):
        euclidean_distance([1.0, 2.0], [1.0, 2.0, 3.0])
