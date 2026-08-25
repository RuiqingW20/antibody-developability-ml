import numpy as np

from gdpa1.training import _valid_pca_components


def test_valid_pca_components_respects_sample_limit():
    assert _valid_pca_components([8, 16, 32], n_samples=10, n_features=100) == [8]


def test_valid_pca_components_has_fallback():
    assert _valid_pca_components([32], n_samples=5, n_features=100) == [4]
