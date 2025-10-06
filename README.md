

# 🧩 Harris Corner Detection: Parameter Effects and Feature Matching

This project explores the Harris Corner Detector, analyzing how key parameters (`k`, `σ`, and threshold `T`) affect corner quality and feature matching results.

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

---

## 🧠 Explanation of Key Parts in `extract_harris`

* **Gradient computation**

  ```python
  Ix = signal.convolve2d(img, sobel_x, ...)
  Iy = signal.convolve2d(img, sobel_y, ...)
  ```

  Sobel filters compute image gradients along **x** and **y**, measuring intensity changes.

* **Second-moment matrix**

  ```python
  Ixx = ndimage.gaussian_filter(Ix * Ix, sigma=sigma)
  ```

  Each gradient product (`Ix²`, `Iy²`, `IxIy`) is smoothed by a Gaussian filter.
  The parameter **σ** controls local averaging—larger values reduce noise but may blur small corners.

* **Harris response**

  ```python
  C = detA - k * (traceA ** 2)
  ```

  Computes the Harris measure `R = det(M) - k * (trace(M))²`,
  where `k` controls sensitivity to edges vs. corners.

* **Thresholding and non-maximum suppression**

  ```python
  C_max = ndimage.maximum_filter(C, size=3)
  mask = (C == C_max) & (C > thresh * C.max())
  ```

  Keeps local maxima in a `3×3` neighborhood exceeding a relative threshold.

* **Corner extraction**

  ```python
  corners = np.stack([xs, ys], axis=1)
  ```

  Returns `(x, y)` coordinates of the strongest corner points.

---

## 📉 Effect of Threshold on Harris Corner Detection

Harris response:
`R = det(M) - k * (trace(M))²`
Corners are detected where `R(x, y) > T`.

Two thresholds were tested:

```
T_abs = 1e-5
T_rel = 0.01 * R_max
```

| ![Relative threshold](./doc/2/blocks_harris.png) | ![Relative threshold](./doc/2/house_harris.png) |
| ------------------------------------------------ | ----------------------------------------------- |
| (a) Relative threshold                           | (b) Relative threshold                          |
| ![Absolute threshold](./doc/1/blocks_harris.png) | ![Absolute threshold](./doc/1/house_harris.png) |
| (c) Absolute threshold                           | (d) Absolute threshold                          |

* **Absolute threshold (1e-5)** → too many false corners.
* **Relative threshold (0.01 × R_max)** → better, contrast-adaptive detections.

✅ **Recommended:** `T = 0.01 × R_max`

---

## ⚙️ Effect of `k` on Edge Suppression

Harris response: `R = det(M) - k * (trace(M))²`

| ![k=0.05](./doc/3/blocks_harris_r.png) | ![k=0.06](./doc/3/blocks_harris.png) |
| -------------------------------------- | ------------------------------------ |
| (a) k = 0.05 → extra edge points       | (b) k = 0.06 → cleaner detection     |

* Lower `k` (e.g., 0.05): more sensitive, edges misclassified as corners.
* Higher `k` (e.g., 0.06): suppresses edges, keeps real corners.

---

## 🌐 Effect of `σ` on Harris Corner Detection

The parameter **σ** controls Gaussian smoothing before computing the Harris response.

| ![σ=1](./doc/4/house_harris_r.png) | ![σ=2](./doc/4/house_harris.png) |
| ---------------------------------- | -------------------------------- |
| (a) σ = 1 → noisy detections       | (b) σ = 2 → cleaner results      |

* Small `σ`: reacts to texture noise (too many false corners).
* Larger `σ`: smoother gradients → more reliable detections.

---

## 📊 Analysis of Detected Keypoints

### Observed Issues

* Too many points on edges or textures.
* Some false detections in noisy areas.
* Repeated corners due to low smoothing.

| Property            | Threshold (T)                                  | Harris Constant (k)              | Smoothing Scale (σ)                        |
| ------------------- | ---------------------------------------------- | -------------------------------- | ------------------------------------------ |
| **Repeatability**   | Proper T improves stability                    | Higher k removes edge points     | Larger σ smooths noise                     |
| **Distinctiveness** | Higher T keeps strong corners                  | Higher k filters edges           | Moderate σ avoids small texture detections |
| **Accuracy**        | Too high T may remove good corners             | Slightly improved with k         | Too large σ blurs corners                  |
| **Stability**       | Relative T (e.g., 0.01Rmax) adapts to contrast | Proper k suppresses noise        | Larger σ improves robustness               |
| **Sparsity**        | Higher T reduces density                       | Higher k reduces false positives | Larger σ merges nearby responses           |

---

## 🔗 Feature Matching and Border Effects

The figure below shows feature matching using Harris corners and SSD-based descriptors.

![SSD Matching](./doc/5/match_ow.png)
*Red: keypoints — Blue: matches.*

### Keypoint Filtering

```python
margin = patch_size // 2
keypoints = np.rint(keypoints).astype(np.int64)
x, y = keypoints[:, 0], keypoints[:, 1]
inside = (x >= margin) & (x < width - margin) & (y >= margin) & (y < height - margin)
filtered_keypoints = keypoints[inside]
```

Ensures patches stay within image boundaries.

### SSD Computation

```python
diff = desc1[:, None, :] - desc2[None, :, :]
ssd_matrix = np.sum(diff**2, axis=2)
```

Computes all pairwise SSDs via NumPy broadcasting.

### One-way Matching

```python
nearest = np.argmin(ssd_matrix, axis=1)
matches = np.column_stack((np.arange(q1), nearest))
```

One-way SSD matching produces many false correspondences —
especially near borders due to convolution padding.

---

## 🧩 Mutual and Ratio Feature Matching

### Mutual Nearest Neighbors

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

Removes one-sided matches but may keep ambiguous ones.

### Ratio Test (Lowe’s Criterion)

```python
best = np.min(distances, axis=1)
second_best = np.partition(distances, 1, axis=1)[:, 1]
ratio = best / (second_best + 1e-8)
valid = ratio < ratio_thresh
matches = np.column_stack((np.arange(q1)[valid], np.argmin(distances, axis=1)[valid]))
```

Filters out ambiguous matches, keeping fewer but more consistent correspondences.

| ![Mutual Matching](./doc/6/match_mutual.png) | ![Ratio Test](./doc/6/match_ratio.png)          |
| -------------------------------------------- | ----------------------------------------------- |
| (a) Mutual matching                          | (b) Ratio test (threshold 0.5): cleaner matches |

---

````


