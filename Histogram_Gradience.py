import os
import matplotlib

if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure
import cv2
import numpy as np


def histogram_of_gradients(image_path="hog_grad_input.jpg", orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), show=True, out_path="histogram_gradience.png"):
    """
    Compute and visualize the Histogram of Oriented Gradients (HOG) for a given image.
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise IOError(f"Could not load image: {image_path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    features, hog_image = hog(
        img,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        visualize=True,
        channel_axis=-1,
        feature_vector=True,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    ax1.imshow(img)
    ax1.set_title("Original")
    ax1.axis("off")

    hog_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))
    ax2.imshow(hog_rescaled, cmap=plt.cm.gray)
    ax2.set_title("HOG Visualization")
    ax2.axis("off")

    plt.tight_layout()

    if matplotlib.get_backend().lower().startswith("agg"):
        plt.savefig(out_path, dpi=150)
        print(f"Saved HOG visualization to: {out_path}")
        plt.close(fig)
    else:
        if show:
            plt.show()

    return features, hog_image


if __name__ == "__main__":
    # Set your input image here for quick testing
    IMG = "hog_grad_input.jpg"
    histogram_of_gradients(image_path=IMG)
