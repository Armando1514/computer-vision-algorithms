# 🧩 Abstract — Harris Corner Detection

This project analyzes the Harris corner detection algorithm, focusing on the influence of key parameters — the Harris constant \(k\), smoothing scale \(\sigma\), and detection threshold \(T\).  
Gradients are computed using Sobel filters, combined into a second-moment matrix, and used to derive the corner response  
\[
R = \det(M) - k(\operatorname{trace}M)^2.
\]
A relative threshold \(T = 0.01R_{\max}\) provides robust, contrast-invariant detection.  
Larger \(\sigma\) values improve stability by smoothing noise, while higher \(k\) suppresses edge-like responses.  
Results show that properly tuned parameters yield sparse, accurate, and repeatable corner detections.

![Harris Corner Detection Example](./corner-detection/doc/6/match_ratio.png)
