import os
import cv2
import matplotlib

# Switch to Agg when no GUI (Linux/WSL/headless)
if not os.environ.get("DISPLAY") and os.name != "nt":
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Centralized paths and settings (edit here)
IMG_THRESH = 'seg_thresh_input.jpg'
IMG_GRAY = 'seg_gray_input.jpg'
IMG_CANNY = 'seg_canny_input.jpg'
SAVE_FIGS_WHEN_HEADLESS = True


def thresholding_demo(image_path=IMG_THRESH):
    image = cv2.imread(image_path)
    if image is None:
        raise IOError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    # Show or save
    title = "Binary Threshold"
    _show_or_save([image[:, :, ::-1], binary], ["Original", title], out_name="thresholding_demo.png")


def thresholding_types_demo(image_path=IMG_GRAY):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Image not found: {image_path}")
    _, th1 = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
    _, th2 = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY_INV)
    _, th3 = cv2.threshold(img, 50, 255, cv2.THRESH_TRUNC)
    _, th4 = cv2.threshold(img, 50, 255, cv2.THRESH_TOZERO)
    _, th5 = cv2.threshold(img, 50, 255, cv2.THRESH_TOZERO_INV)
    titles = ['Original', 'Binary', 'Binary_INV', 'Trunc', 'ToZero', 'ToZero_INV']
    images = [img, th1, th2, th3, th4, th5]
    _show_or_save(images, titles, cols=3, out_name="thresholding_types_demo.png", cmap='gray')


def otsu_threshold_demo(image_path=IMG_GRAY):
    img = cv2.imread(image_path, 0)
    if img is None:
        raise IOError(f"Image not found: {image_path}")
    val, otsu_thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print("Otsu optimal threshold:", val)
    _show_or_save([otsu_thresh], ["Otsu's Binary"], out_name="otsu_threshold_demo.png", cmap='gray')


def otsu_optimal_value_demo(image_path=IMG_GRAY):
    img = cv2.imread(image_path, 0)
    if img is None:
        raise IOError(f"Image not found: {image_path}")
    val, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    print("Optimal Threshold value:", val)
    _show_or_save([img, otsu], ["Original", "Otsu Thresholded"], cols=2, out_name="otsu_optimal_value_demo.png", cmap='gray')


def canny_hough_demo(image_path=IMG_CANNY):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Image not found: {image_path}")
    blur = cv2.GaussianBlur(img, (5,5), 1.2)
    edges = cv2.Canny(blur, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi/180, 120)
    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if lines is not None:
        for l in lines:
            rho,theta = l[0]
            a,b = np.cos(theta), np.sin(theta)
            x0,y0 = a*rho, b*rho
            pt1 = (int(x0+1000*(-b)), int(y0+1000*(a)))
            pt2 = (int(x0-1000*(-b)), int(y0-1000*(a)))
            cv2.line(color, pt1, pt2, (0,0,255), 2)
    _show_or_save([color[:,:,::-1], edges], ["Hough Lines", "Canny Edges"], cols=2, out_name="canny_hough_demo.png", cmap=[None, 'gray'])


# Utility to show or save depending on backend

def _show_or_save(images, titles, cols=None, out_name="figure.png", cmap=None):
    if not isinstance(images, (list, tuple)):
        images = [images]
    if not isinstance(titles, (list, tuple)):
        titles = [titles]
    n = len(images)
    if cols is None:
        cols = n
    rows = int(np.ceil(n / cols))

    # Normalize cmap to list per image
    if cmap is None:
        cmaps = [None]*n
    elif isinstance(cmap, str):
        cmaps = [cmap]*n
    else:
        cmaps = list(cmap) + [None]*max(0, n - len(cmap))

    fig = plt.figure(figsize=(5*cols, 4*rows))
    for i, (im, t) in enumerate(zip(images, titles), start=1):
        ax = plt.subplot(rows, cols, i)
        ax.imshow(im, cmap=cmaps[i-1])
        ax.set_title(t)
        ax.axis('off')
    plt.tight_layout()

    if matplotlib.get_backend().lower().startswith('agg'):
        if SAVE_FIGS_WHEN_HEADLESS:
            plt.savefig(out_name, dpi=150)
            print(f"Saved figure to: {out_name}")
        plt.close(fig)
    else:
        plt.show()


if __name__ == '__main__':
    # Define input paths here (update file names as needed)
    # IMG_THRESH = 'seg_thresh_input.jpg'
    # IMG_GRAY   = 'seg_gray_input.jpg'
    # IMG_CANNY  = 'seg_canny_input.jpg'

    # Run default demos so script produces output immediately
    try:
        thresholding_demo()
        thresholding_types_demo()
        otsu_threshold_demo()
        otsu_optimal_value_demo()
        canny_hough_demo()
        print("All segmentation demos completed.")
    except Exception as e:
        print(f"Error: {e}")
