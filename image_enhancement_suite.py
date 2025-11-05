import cv2, numpy as np, matplotlib.pyplot as plt
def image_enhancement_suite(image_path='lena.jpg', gamma=0.5, show=True):
    img = cv2.resize(cv2.imread(image_path, cv2.IMREAD_GRAYSCALE), (256, 256))
    
    if img is None: raise IOError(f"Could not load {image_path}")
    negative, log_img = 255 - img, np.uint8(255 * (np.log1p(img) / np.log1p(255)))
    
    power_law, hist_eq = np.uint8(255 * ((img / 255.0) ** gamma)), cv2.equalizeHist(img)
    
    min_val, max_val = np.min(img), np.max(img)
    
    contrast_stretch = np.uint8((img - min_val) * 255 / max(1, max_val - min_val))
    
    mean_filter, gaussian = cv2.blur(img, (5, 5)), cv2.GaussianBlur(img, (5, 5), 0)
    
    laplacian = np.uint8(np.absolute(cv2.Laplacian(img, cv2.CV_64F)))
    
    sobelx, sobely = cv2.Sobel(img, cv2.CV_64F, 1, 0, 3), cv2.Sobel(img, cv2.CV_64F, 0, 1, 3)
    
    sobel = np.uint8((cv2.magnitude(sobelx, sobely) / (np.max(cv2.magnitude(sobelx, sobely)) + 1e-8)) * 255)
    
    titles = ['Original', 'Negative', 'Log', f'Gamma ({gamma})', 'Hist Eq', 'Contrast', 'Mean', 'Gaussian', 'Laplacian', 'Sobel']
    
    images = [img, negative, log_img, power_law, hist_eq, contrast_stretch, mean_filter, gaussian, laplacian, sobel]
    if show:
        plt.figure(figsize=(15, 10))
        for i, (im, title) in enumerate(zip(images, titles)): plt.subplot(3, 4, i+1); plt.imshow(im, cmap='gray'); plt.title(title); plt.axis('off')
        plt.tight_layout(); plt.show()
if __name__ == '__main__': image_enhancement_suite('images/val_step6999_0002.png', gamma=0.9, show=True)
