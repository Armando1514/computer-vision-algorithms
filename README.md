# 🧩 Abstract — Harris Corner Detection

This project explores the Harris corner detector and how its parameters affect results.  
Gradients are computed with Sobel filters, smoothed with a Gaussian, and used to form the Harris response:

**R = det(M) – k × (trace(M))²**

A relative threshold (`T = 0.01 × R_max`) gives stable, contrast-adaptive detections.  
Increasing **σ** smooths noise for cleaner corners, while higher **k** reduces false edge detections.  
Proper tuning yields fewer, more accurate, and repeatable corners.
![Harris Corner Detection Example](./corner-detection/doc/6/match_ratio.png)
