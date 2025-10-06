"""Implementation of descriptor matching methods.

Coordinate convention:
- Images: img[row, col] or img[y, x]
- Keypoints: stored as [x, y] where x=col, y=row
- Gradients: Ix = horizontal (along x/columns), Iy = vertical (along y/rows)
"""

from typing import Literal

import numpy as np


def ssd(desc1: np.ndarray, desc2: np.ndarray) -> np.ndarray:
    """Compute the sum of squared differences (SSD) between two descriptor sets.

    Args:
        desc1 (np.ndarray): Descriptor set 1 of shape (q1, feature_dim).
        desc2 (np.ndarray): Descriptor set 2 of shape (q2, feature_dim).

    Returns:
        np.ndarray: SSD distances of shape (q1, q2).
    """
    assert desc1.shape[1] == desc2.shape[1]
    
    diff = desc1[:, None, :] - desc2[None, :, :]

    ssd_matrix = np.sum(diff ** 2, axis=2)

    return ssd_matrix


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    method: Literal["one_way", "mutual", "ratio"] = "one_way",
    ratio_thresh: float = 0.5,
) -> np.ndarray:
    """Match feature descriptors between two sets.

    Args:
        desc1 (np.ndarray): Descriptor set 1 of shape (q1, feature_dim).
        desc2 (np.ndarray): Descriptor set 2 of shape (q2, feature_dim).
        method (Literal["one_way", "mutual", "ratio"], optional): Matching method.
        ratio_thresh (float, optional): Ratio threshold for matching.

    Returns:
        np.ndarray: Array of shape (m x 2) storing the indices of the matches.
    """
    assert (
        desc1.shape[1] == desc2.shape[1]
    ), f"Feature dimensions do not match: {desc1.shape[1]} vs {desc2.shape[1]}"

    # Handle empty descriptor sets
    if desc1.shape[0] == 0 or desc2.shape[0] == 0:
        print("Warning: One of the descriptor sets is empty. No matches can be found.")
        return np.empty((0, 2), dtype=int)

    distances = ssd(desc1, desc2)
    q1, q2 = desc1.shape[0], desc2.shape[0]
    matches = None
    if method == "one_way":  # Query the nearest neighbor for each keypoint in image 1
        nearest_indices = np.argmin(distances, axis=1) 
        matches = np.column_stack((np.arange(q1), nearest_indices))

    elif method == "mutual":
        nearest_1to2 = np.argmin(distances, axis=1)  # for each row index of smallest value

        nearest_2to1 = np.argmin(distances, axis=0)  # for each columnndex of smallest value

        mutual_matches = []
        for i in range(len(nearest_1to2)):
            j = nearest_1to2[i]      
            if nearest_2to1[j] == i: # chck if image2[j] also prefers image1[i]
                mutual_matches.append([i, j])

        matches = np.array(mutual_matches)
        return matches
    elif method == "ratio":
        best = np.min(distances, axis=1) 

        second_best = np.partition(distances, 1, axis=1)[:, 1]  

        ratio = best / (second_best + 1e-8)  # small value avoids divison  zero

        nearest_1to2 = np.argmin(distances, axis=1)

        #keep only matches where the ratio is below the threshold
        valid = ratio < ratio_thresh

        matches = np.column_stack((np.arange(q1)[valid], nearest_1to2[valid]))

    else:
        raise NotImplementedError(f"Unknown matching method {method}.")
    return matches

