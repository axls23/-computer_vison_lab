import os
import cv2 as cv
import numpy as np
import matplotlib

# Switch to non-interactive backend when no display is available (Linux/WSL/headless)
if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Edge relaxation and visualization

def edge_relaxation(image_path="actor.jpg", lam=0.5, iters=12, thresh=0.5, save_output=True, out_prefix="edge_relaxation"):
    img = cv.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}. Please check the path!")
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    blur = cv.GaussianBlur(gray, (5,5), 1.2)
    gx = cv.Sobel(blur, cv.CV_32F, 1, 0, ksize=3)
    gy = cv.Sobel(blur, cv.CV_32F, 0, 1, ksize=3)
    mag = cv.magnitude(gx, gy)
    hi = np.percentile(mag, 99)
    P0 = np.clip(mag / (hi + 1e-6), 0, 1).astype(np.float32)

    kernel = np.array([[0.5,1.0,0.5],
                       [1.0,0.0,1.0],
                       [0.5,1.0,0.5]], dtype=np.float32)
    kernel /= kernel.sum()

    def relax(P, lam=0.5, iters=10):
        Pk = P.copy()
        for _ in range(iters):
            mean_nb = cv.filter2D(Pk, -1, kernel, borderType=cv.BORDER_REPLICATE)
            Pk = np.clip(Pk + lam*(mean_nb - Pk), 0, 1)
        return Pk

    final_P = relax(P0, lam=lam, iters=iters)
    edge_relaxed = (final_P > thresh).astype(np.uint8)*255

    # Build figure
    fig = plt.figure(figsize=(12,8))
    titles = ['Input', 'Sobel magnitude', 'Relaxed probability', 'Thresholded relaxed edges']
    images = [cv.cvtColor(img, cv.COLOR_BGR2RGB),
              cv.normalize(mag,None,0,255,cv.NORM_MINMAX).astype(np.uint8),
              (final_P*255).astype(np.uint8),
              edge_relaxed]

    for i,(t,im) in enumerate(zip(titles,images)):
        ax = plt.subplot(2,2,i+1)
        ax.imshow(im, cmap='gray')
        ax.set_title(t)
        ax.axis('off')
    plt.tight_layout()

    # Show or save depending on backend
    if matplotlib.get_backend().lower().startswith('agg'):
        fig_path = f"{out_prefix}_figure.png"
        plt.savefig(fig_path, dpi=150)
        print(f"No GUI backend detected; saved visualization to: {fig_path}")
        plt.close(fig)
    else:
        plt.show()

    # Optionally save edge map
    if save_output:
        edge_path = f"{out_prefix}_edges.png"
        cv.imwrite(edge_path, edge_relaxed)
        print(f"Saved thresholded relaxed edges to: {edge_path}")

    return final_P, edge_relaxed

if __name__ == "__main__":
    # Update the image path as needed
    edge_relaxation()
