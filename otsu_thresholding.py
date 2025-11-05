import cv2
import numpy as np
import matplotlib.pyplot as plt

def otsu_segmentation(image_path, resize_to=(256, 256), show=True, save_grid=False, grid_path='otsu_thresholding.png'):
    """Apply Otsu thresholding using OpenCV's implementation."""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        raise IOError(f"Could not load image from {image_path}")
    if resize_to:
        
        img = cv2.resize(img, resize_to)
        
    thresh, result = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    hist, bins = np.histogram(img.flatten(), 256, [0, 256])
    
    if show or save_grid:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(img, cmap='gray'); axes[0].set_title('Original'); axes[0].axis('off')
        axes[1].bar(bins[:-1], hist, width=1); axes[1].axvline(thresh, color='r', linestyle='--', label=f'Otsu Threshold: {thresh:.0f}'); axes[1].set_title('Histogram'); axes[1].legend()
        axes[2].imshow(result, cmap='gray'); axes[2].set_title(f'Otsu Result (t={thresh:.0f})'); axes[2].axis('off')
        plt.tight_layout()
        
        if save_grid:
            plt.savefig(grid_path, dpi=150)
            print(f"Saved to {grid_path}")
        plt.show() if show else plt.close()
    return {'threshold': thresh, 'result': result}

if __name__ == '__main__':
    otsu_segmentation('images/val_step6999_0002.png', show=True, save_grid=False)

