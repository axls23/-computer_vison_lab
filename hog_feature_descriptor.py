import os
import matplotlib

# Switch to non-interactive backend if no DISPLAY (Linux/WSL/headless)
if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure
import cv2
import numpy as np


def hog_feature_descriptor(
    image_path="hog_input.jpg",
    orientations=8,
    pixels_per_cell=(16, 16),
    cells_per_block=(1, 1),
    show=True,
    save_vis_when_headless=True,
    vis_out_path="hog_visualization.png",
):
    """
    Extract and visualize HOG (Histogram of Oriented Gradients) features from an image.

    Args:
        image_path (str): Path to input image (set this at the top for convenience)
        orientations (int): Number of orientation bins
        pixels_per_cell (tuple): Size (in pixels) of a cell
        cells_per_block (tuple): Number of cells in each block
        show (bool): Display visualization if interactive backend is available
        save_vis_when_headless (bool): Save visualization to file when running headless
        vis_out_path (str): Output path for saved visualization

    Returns:
        tuple: (hog_features, hog_image, original_image_rgb)
    """
    # Load image from path (BGR) and convert to RGB for plotting
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise IOError(f"Could not load image from {image_path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    print(f"Image shape: {image.shape}")

    # Extract HOG features and visualization
    hog_features, hog_image = hog(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        visualize=True,
        channel_axis=-1,
        feature_vector=True,
    )

    print(f"\n=== HOG Parameters ===")
    print(f"Orientations: {orientations}")
    print(f"Pixels per cell: {pixels_per_cell}")
    print(f"Cells per block: {cells_per_block}")
    print(f"HOG feature vector length: {len(hog_features)}")
    print(f"HOG image shape: {hog_image.shape}")

    # Create side-by-side visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

    ax1.axis('off')
    ax1.imshow(image)
    ax1.set_title('Original Image', fontsize=14)

    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))
    ax2.axis('off')
    ax2.imshow(hog_image_rescaled, cmap=plt.cm.gray)
    ax2.set_title('Histogram of Oriented Gradients', fontsize=14)

    plt.tight_layout()

    if matplotlib.get_backend().lower().startswith('agg'):
        if save_vis_when_headless:
            plt.savefig(vis_out_path, dpi=150)
            print(f"Saved HOG visualization to: {vis_out_path}")
        plt.close(fig)
    else:
        if show:
            plt.show()

    return hog_features, hog_image, image


def explain_hog_parameters():
    print("\n" + "="*60)
    print("HOG (Histogram of Oriented Gradients) Parameters Explained")
    print("="*60)
    print("1. orientations: Number of orientation bins (typically 8-9)")
    print("   - More bins = more detailed orientation info but higher dimensionality")
    print("\n2. pixels_per_cell: Size of each cell in pixels (e.g., (8,8) or (16,16))")
    print("   - Smaller cells = more detailed features but higher dimensionality")
    print("\n3. cells_per_block: Number of cells per block (e.g., (1,1), (2,2))")
    print("   - Used for local contrast normalization")
    print("   - Larger blocks = more robust to illumination changes")
    print("\n4. visualize: Returns an image that highlights gradients and edges")
    print("\n5. channel_axis: Which axis represents color channels (-1 for last)")
    print("="*60)


def compare_hog_parameters(image_path="hog_input.jpg"):
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise IOError(f"Could not load image from {image_path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    params = [
        {"orientations": 8, "pixels_per_cell": (8, 8), "cells_per_block": (1, 1)},
        {"orientations": 8, "pixels_per_cell": (16, 16), "cells_per_block": (1, 1)},
        {"orientations": 9, "pixels_per_cell": (8, 8), "cells_per_block": (2, 2)},
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')

    for i, param in enumerate(params):
        _, hog_img = hog(image, visualize=True, channel_axis=-1, **param)
        hog_img_rescaled = exposure.rescale_intensity(hog_img, in_range=(0, 10))

        row, col = (0, i+1) if i < 2 else (1, i-2)
        axes[row, col].imshow(hog_img_rescaled, cmap=plt.cm.gray)
        axes[row, col].set_title(
            f'Orientations: {param["orientations"]}\n'
            f'Cell: {param["pixels_per_cell"]}\n'
            f'Block: {param["cells_per_block"]}'
        )
        axes[row, col].axis('off')

    axes[1, 2].axis('off')

    plt.tight_layout()

    if matplotlib.get_backend().lower().startswith('agg'):
        plt.savefig("hog_compare.png", dpi=150)
        print("Saved parameter comparison to: hog_compare.png")
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    print("HOG Feature Descriptor Demo")
    print("="*50)

    try:
        explain_hog_parameters()

        # Define your image path here to make input easy
        IMG = "hog_input.jpg"  # <- set this to your image filename

        print("\n1. Basic HOG extraction with your image:")
        features, hog_vis, orig_img = hog_feature_descriptor(image_path=IMG)

        print("\n2. Comparing different HOG parameters:")
        compare_hog_parameters(image_path=IMG)

    except Exception as e:
        print(f"Error: {e}")
