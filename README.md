# Harris Corner Detection: Parameter Effects and Feature Matching

---

## 🚀 How to Run

1. **Clone this repository**
   ```bash
   git clone https://github.com/yourusername/harris-corner-detection.git
   cd harris-corner-detection

2. **Create a virtual environment (recommended)**

   * **On Windows**

     ```bash
     python -m venv cv_env
     cv_env\Scripts\activate
     ```
   * **On macOS / Linux**

     ```bash
     python3 -m venv cv_env
     source cv_env/bin/activate
     ```

3. **Install required packages**

   ```bash
   pip install -r requirements.txt
   ```

4. **Run the notebook or script**

   ```bash
   jupyter notebook
   ```

   or

   ```bash
   python main.py
   ```



------

# Explanation of Key Parts in the `extract_harris` Function

- **Gradient computation:**  
  ```python
  Ix = signal.convolve2d(img, sobel_x, ...)
  Iy = signal.convolve2d(img, sobel_y, ...)


Sobel filters compute the image gradients in (x) and (y), used to measure intensity changes and form the structure tensor.

- **Second-moment matrix:**

  ```python
  Ixx = ndimage.gaussian_filter(Ix * Ix, sigma=sigma)
  ```

  Each gradient product ((I_x^2), (I_y^2), (I_xI_y)) is smoothed by a Gaussian filter.
   The parameter (\sigma) controls local averaging—larger (\sigma) reduces noise but may blur small corners.

- **Harris response:**

  ```python
  C = detA - k * (traceA ** 2)
  ```

  Computes the Harris measure (R = \det(M) - k(\operatorname{trace}M)^2), where (k) controls sensitivity to edges vs. corners.

- **Thresholding and non-maximum suppression:**

  ```python
  C_max = ndimage.maximum_filter(C, size=3)
  mask = (C == C_max) & (C > thresh * C.max())
  ```

  Keeps local maxima in a (3\times3) neighborhood exceeding a relative threshold, removing weak and duplicate detections.

- **Corner extraction:**

  ```python
  corners = np.stack([xs, ys], axis=1)
  ```

  Returns ((x, y)) coordinates of the remaining strong points as detected corners.

------

# Effect of Threshold on Harris Corner Detection

The Harris response is (R = \det(M) - k(\operatorname{trace}M)^2),
 and corners are detected where (R(x,y) > T). Two thresholds were tested:

[
 T_{\text{abs}} = 10^{-5}, \qquad T_{\text{rel}} = 0.01 , R_{\max}.
 ]

| ![img](./doc/2/blocks_harris.png) | ![img](./doc/2/house_harris.png) |
| --------------------------------- | -------------------------------- |
| (a) Relative threshold            | (b) Relative threshold           |
| ![img](./doc/1/blocks_harris.png) | ![img](./doc/1/house_harris.png) |
| (c) Absolute threshold            | (d) Absolute threshold           |

With the absolute threshold (10^{-5}), almost every small gradient change is detected, producing many false corners (Figures c, d).
 Because the response (R) depends on image contrast, a fixed value cannot adapt: in bright images too many points pass, while in low-contrast ones few or none are detected.
 The relative threshold (0.01 R_{\max}) scales with the image, keeping only strong, well-localized corners (Figures a, b).

**Recommended:** (T = \alpha R_{\max}) with (\alpha = 0.01), which yields more stable and selective corner detections than a fixed threshold.

------

# Effect of (k) on Edge Suppression in Harris Corner Detection

The Harris response is:

[
 R = \det(M) - k , (\operatorname{trace}(M))^2,
 ]

where the parameter (k) controls how strongly the detector penalizes edges compared to real corners.

| ![img](./doc/3/blocks_harris_r.png)              | ![img](./doc/3/blocks_harris.png)            |
| ------------------------------------------------ | -------------------------------------------- |
| (a) (k = 0.05): extra points along edges (green) | (b) (k = 0.06): cleaner, edge points removed |

When (k = 0.05), the detector is more sensitive and treats some edges as corners (visible in (a)).
 Increasing (k) to (0.06) makes the algorithm stricter:
 it penalizes edge-like regions with one strong gradient direction,
 so only points with strong gradients in both directions (true corners) remain.

------

# Effect of (\sigma) on Harris Corner Detection

The parameter (\sigma) controls the size of the Gaussian window used to smooth image gradients before computing the Harris response.
 A larger (\sigma) means gradients are averaged over a wider area, which reduces noise and merges nearby weak responses.

| ![img](./doc/4/house_harris_r.png)   | ![img](./doc/4/house_harris.png)           |
| ------------------------------------ | ------------------------------------------ |
| (a) (\sigma = 1): many false corners | (b) (\sigma = 2): cleaner corner detection |

When (\sigma = 1), the detector reacts to small texture changes in the bricks and edges, leading to many false positives.
 By increasing (\sigma) to 2, the gradients are smoothed, and the detector focuses on stronger, well-defined structures like roof and window corners.
 This produces fewer but more reliable detections.

------

# Analysis of Detected Keypoints and Parameter Influence

### Observed Issues

- Too many points appear on edges or textured areas instead of true corners.
- A few false detections occur in noisy regions.
- Some corners are detected multiple times due to low smoothing.

| Property            | Threshold ((T))                                              | Harris constant ((k))                        | Smoothing scale ((\sigma))                               |
| ------------------- | ------------------------------------------------------------ | -------------------------------------------- | -------------------------------------------------------- |
| **Repeatability**   | Too low (T) causes unstable detections; proper (T) improves consistency. | Higher (k) removes unstable edge points.     | Larger (\sigma) smooths noise and stabilizes detections. |
| **Distinctiveness** | Low (T) includes weak points; higher (T) keeps strong corners. | Higher (k) filters edges, keeping junctions. | Moderate (\sigma) avoids small texture detections.       |
| **Accuracy**        | High (T) may remove precise corners; balance needed.         | (k) slightly improves edge selectivity.      | Too large (\sigma) blurs corners.                        |
| **Stability**       | Relative (T) (e.g., (0.01R_{\max})) adapts to contrast and improves robustness. | Proper (k) suppresses edge noise.            | Larger (\sigma) reduces noise sensitivity.               |
| **Sparsity**        | Higher (T) reduces corner density.                           | Higher (k) reduces false positives.          | Larger (\sigma) merges nearby responses.                 |

*Table: Influence of (T), (k), and (\sigma) on keypoint properties.*

------

# Feature Matching and Border Effects

Figure below shows feature matching between two images using Harris corners and a simple SSD-based descriptor.
 Each red point marks a detected keypoint, and the blue lines show the matches found by the algorithm.

![img](./doc/5/match_ow.png)
 *One-way SSD matching result. Red points are keypoints and blue lines connect the matched pairs.*

### Keypoint filtering

Before extracting (9\times9) patches, keypoints too close to the image borders are removed:

```python
margin = patch_size // 2
keypoints = np.rint(keypoints).astype(np.int64)
x, y = keypoints[:, 0], keypoints[:, 1]
inside = (x >= margin) & (x < width - margin) & \
         (y >= margin) & (y < height - margin)
filtered_keypoints = keypoints[inside]
```

This ensures patches don’t extend outside the image.

### SSD computation

Each patch from image 1 is compared with each from image 2 using the Sum of Squared Differences (SSD):

```python
diff = desc1[:, None, :] - desc2[None, :, :]
ssd_matrix = np.sum(diff**2, axis=2)
```

Smaller SSD means higher similarity.

### One-way matching

Each keypoint in image 1 picks its best match in image 2:

```python
nearest = np.argmin(ssd_matrix, axis=1)
matches = np.column_stack((np.arange(q1), nearest))
```

This creates one-way matches (not necessarily mutual).

### Discussion

Many incorrect matches appear because one-way SSD doesn’t enforce geometric consistency.
 Some false matches also appear near image borders since the Harris detector uses padded convolutions that can produce artificial corners.

------

# Mutual and Ratio Feature Matching

### Mutual nearest neighbors

A match ((i, j)) is kept only if descriptor (i) in image 1 matches (j) in image 2 **and** (j)’s nearest neighbor in image 1 is also (i).

```python
nearest_1to2 = np.argmin(distances, axis=1)
nearest_2to1 = np.argmin(distances, axis=0)

mutual_matches = []
for i in range(len(nearest_1to2)):
    j = nearest_1to2[i]
    if nearest_2to1[j] == i:
        mutual_matches.append([i, j])
matches = np.array(mutual_matches)
```

This reduces one-sided false correspondences, but some ambiguous matches remain.

### Ratio test (Lowe’s criterion)

Keep only matches where the best SSD is clearly smaller than the second-best:

```python
best = np.min(distances, axis=1)
second_best = np.partition(distances, 1, axis=1)[:, 1]
ratio = best / (second_best + 1e-8)
valid = ratio < ratio_thresh
matches = np.column_stack((np.arange(q1)[valid], np.argmin(distances, axis=1)[valid]))
```

The ratio test removes ambiguous matches.
 Fewer but more spatially consistent matches remain.

| ![img](./doc/6/match_mutual.png) | ![img](./doc/6/match_ratio.png)                 |
| -------------------------------- | ----------------------------------------------- |
| (a) Mutual matching              | (b) Ratio test (threshold 0.5): cleaner matches |

------

