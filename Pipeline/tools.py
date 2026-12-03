"""
Small computation helpers shared by every module (no dependency on the project).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_rng(seed: int = 0) -> np.random.Generator:
    """
    Create a numpy random generator with a fixed seed.
    ---
    Parameters:
    - seed (type:int): Seed of the generator
    ---
    Returns:
    - rng(type:numpy.random.Generator): The random generator
    """
    return np.random.default_rng(seed)


def zscore(X: np.ndarray, mean=None, std=None):
    """
    Z-score every column of a matrix. Pass mean/std to reuse the statistics of a reference set.
    ---
    Parameters:
    - X (type:numpy.ndarray): Matrix (samples x features) to standardise
    - mean (type:numpy.ndarray or None): Column means to reuse (None = computed on X)
    - std (type:numpy.ndarray or None): Column standard deviations to reuse (None = computed on X)
    ---
    Returns:
    - Z(type:numpy.ndarray): Standardised matrix
    - mean(type:numpy.ndarray): Column means used
    - std(type:numpy.ndarray): Column standard deviations used (zeros replaced by 1)
    """
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
    return (X - mean) / std, mean, std


def unit(v: np.ndarray) -> np.ndarray:
    """
    Normalise every vector (last dimension) to a norm of 1.
    ---
    Parameters:
    - v (type:numpy.ndarray): Vector or matrix of vectors
    ---
    Returns:
    - v_unit(type:numpy.ndarray): Vectors divided by their norm
    """
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def top_k_indices(S: np.ndarray, k: int) -> np.ndarray:
    """
    Indices of the k largest values of every row, sorted by decreasing value.
    ---
    Input:
    - S (type:numpy.ndarray): Score matrix (rows x columns)
    - k (type:int): Number of indices to keep per row
    ---
    Output:
    - idx(type:numpy.ndarray): Matrix (rows x k) of column indices
    """
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def top_n_binary(scores: np.ndarray, n: int) -> np.ndarray:
    """
    Boolean matrix that is True for the n best columns of every row.
    ---
    Parameters:
    - scores (type:numpy.ndarray): Score matrix (rows x columns)
    - n (type:int): Number of columns to flag per row
    ---
    Returns:
    - B(type:numpy.ndarray): Boolean matrix of the same shape as scores
    """
    B = np.zeros(scores.shape, dtype=bool)
    np.put_along_axis(B, top_k_indices(scores, n), True, axis=1)
    return B


def rank_matrix(scores: np.ndarray) -> np.ndarray:
    """
    Rank of every column within every row (1 = best score).
    ---
    Parameters:
    - scores (type:numpy.ndarray): Score matrix (rows x columns)
    ---
    Returns:
    - ranks(type:numpy.ndarray): Integer matrix of ranks, same shape as scores
    """
    return (-scores).argsort(axis=1).argsort(axis=1) + 1


def column_ranks(S: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """
    Rank (1 = best) of a few columns within every row, without sorting the whole matrix.
    ---
    Parameters:
    - S (type:numpy.ndarray): Score matrix (rows x columns)
    - cols (type:numpy.ndarray): Positions of the columns to rank
    ---
    Returns:
    - ranks(type:numpy.ndarray): Matrix (rows x len(cols)) of ranks
    """
    return np.stack([(S > S[:, [c]]).sum(axis=1) + 1 for c in cols], axis=1)


def jaccard_from_binary(B: np.ndarray) -> np.ndarray:
    """
    Jaccard similarity between every pair of rows of a binary matrix.
    ---
    Parameters:
    - B (type:numpy.ndarray): Binary matrix (n x m)
    ---
    Returns:
    - sim(type:numpy.ndarray): Similarity matrix (n x n)
    """
    B = B.astype(np.float32)
    inter = B @ B.T
    sizes = B.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    return inter / np.maximum(union, 1.0)


def spearman(a, b) -> float:
    """
    Spearman correlation between two vectors.
    ---
    Parameters:
    - a (type:array-like): First vector
    - b (type:array-like): Second vector
    ---
    Returns:
    - rho(type:float): Spearman correlation coefficient
    """
    return float(pd.Series(np.asarray(a)).corr(pd.Series(np.asarray(b)), method="spearman"))
