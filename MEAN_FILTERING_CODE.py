import os
import cv2
import numpy as np
import matplotlib

# Auto-select non-interactive backend in headless environments
if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


def mean_filter(image_path="mean_input.jpg", ksize=3, out_path="mean_filtered.png", show=True):
    """
    Apply a mean (box) filter to a grayscale image and visualize the result.

    Args:
        image_path (str): Path to input image (color or grayscale)
        ksize (int): Kernel size (odd) for the mean filter
        out_path (str): Where to save visualization when headless
        show (bool): Show the figure when a GUI backend is available
    """
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be a positive odd integer, e.g., 3, 5, 7")

    # Load and convert to grayscale for filtering
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise IOError(f"Could not load image: {image_path}")
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Mean filter
    mean_filtered = cv2.blur(gray, (ksize, ksize))

    # Visualization
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].imshow(gray, cmap="gray")
    ax[0].set_title("Original (Gray)")
    ax[0].axis("off")

    ax[1].imshow(mean_filtered, cmap="gray")
    ax[1].set_title(f"Mean Filtered (ksize={ksize})")
    ax[1].axis("off")

    plt.tight_layout()

    if matplotlib.get_backend().lower().startswith("agg"):
        plt.savefig(out_path, dpi=150)
        print(f"Saved visualization to: {out_path}")
        plt.close(fig)
    else:
        if show:
            plt.show()

    return mean_filtered


if __name__ == "__main__":
    # Quick test: set input and desired kernel size
    mean_filter(image_path="mean_input.jpg", ksize=3)
