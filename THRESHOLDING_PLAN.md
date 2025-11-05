Otsu and Optimal Thresholding

## Overview
This document outlines the plan for implementing Otsu thresholding and optimal thresholding algorithms for image segmentation.

## 1. Algorithm Understanding

### 1.1 Otsu's Thresholding
**Purpose**: Automatically determine the optimal threshold value that minimizes intra-class variance (or maximizes between-class variance).

**Algorithm Steps**:
1. Compute image histogram (probability distribution of pixel intensities)
2. For each possible threshold value t (0-255):
   - Separate pixels into two classes: background (≤t) and foreground (>t)
   - Calculate between-class variance: σ²B(t) = ω₀(t)ω₁(t)[μ₀(t) - μ₁(t)]²
     - ω₀(t): probability of background class
     - ω₁(t): probability of foreground class
     - μ₀(t): mean intensity of background
     - μ₁(t): mean intensity of foreground
3. Select threshold t* that maximizes σ²B(t)
4. Apply binary thresholding using the optimal threshold

**Key Properties**:
- Works best for bimodal histograms
- Assumes two classes (background/foreground)
- No parameters needed (fully automatic)

### 1.2 Optimal Thresholding (Iterative Method)
**Purpose**: Alternative method that iteratively refines the threshold until convergence.

**Algorithm Steps**:
1. Initialize threshold T₀ = (min + max) / 2 or mean intensity
2. Iterate until convergence:
   - Separate pixels into two groups: ≤T and >T
   - Calculate new threshold: T_new = (μ₁ + μ₂) / 2
     - μ₁: mean of pixels ≤ T
     - μ₂: mean of pixels > T
   - If |T_new - T| < ε (convergence), stop
   - Otherwise, set T = T_new and repeat
3. Apply binary thresholding using final threshold

**Key Properties**:
- Simpler than Otsu but may converge to different result
- Requires convergence threshold parameter
- Good for images with clear intensity separation

## 2. Implementation Structure

### 2.1 File Organization
Create: `thresholding_methods.py`

** apply Functions**:
```python
1. otsu_threshold(image) -> threshold_value, binary_image
2. optimal_threshold(image, initial_threshold=None, epsilon=1.0) -> threshold_value, binary_image
3. thresholding_comparison(image_path, show=True, save=False) -> comparison_results
4. Helper functions:
   - compute_histogram(image)
   - between_class_variance(histogram, threshold)
```


