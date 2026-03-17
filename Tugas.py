import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
from scipy import ndimage

# ==========================================
# 1. FUNGSI METRIK EVALUASI 
# ==========================================
def calculate_metrics(clean, noisy):
    mse = np.mean((clean.astype(float) - noisy.astype(float)) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    # SSIM Simplified Implementation 
    def ssim(img1, img2):
        C1, C2 = (0.01 * 255)**2, (0.03 * 255)**2
        mu1 = cv2.GaussianBlur(img1.astype(float), (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(img2.astype(float), (11, 11), 1.5)
        mu1_sq, mu2_sq, mu1_mu2 = mu1**2, mu2**2, mu1*mu2
        sigma1_sq = cv2.GaussianBlur(img1.astype(float)**2, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(img2.astype(float)**2, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(img1.astype(float)*img2.astype(float), (11, 11), 1.5) - mu1_mu2
        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2)) / ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
        return np.mean(ssim_map)
    
    return mse, psnr, ssim(clean, noisy)

# ==========================================
# 2. GENERASI NOISE 
# ==========================================
def add_noise(img, mode='gaussian'):
    if mode == 'gaussian':
        noise = np.random.normal(0, 25, img.shape)
        return np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    elif mode == 'salt_pepper':
        noisy = img.copy()
        prob = 0.05
        # Salt
        noisy[np.random.random(img.shape) < prob/2] = 255
        # Pepper
        noisy[np.random.random(img.shape) < prob/2] = 0
        return noisy
    elif mode == 'speckle':
        noise = np.random.normal(0, 0.1, img.shape)
        noisy = img + img * noise
        return np.clip(noisy, 0, 255).astype(np.uint8)

# ==========================================
# 3. PIPELINE RESTORASI & EVALUASI
# ==========================================
def run_evaluation(img_path="original.jpg"):
    # Load Image
    original = cv2.imread(img_path, 0)
    if original is None:
        print("Citra asli tidak ditemukan, membuat test pattern...")
        original = np.zeros((256, 256), dtype=np.uint8)
        cv2.rectangle(original, (50, 50), (200, 200), 255, -1)
        cv2.circle(original, (128, 128), 50, 128, -1)

    noise_types = ['gaussian', 'salt_pepper', 'speckle']
    
    filters = {
        'Mean 3x3': lambda x: cv2.blur(x, (3, 3)),
        'Mean 7x7': lambda x: cv2.blur(x, (7, 7)),
        'Gaussian σ=1': lambda x: cv2.GaussianBlur(x, (5, 5), 1),
        'Gaussian σ=3': lambda x: cv2.GaussianBlur(x, (9, 9), 3),
        'Median 3x3': lambda x: cv2.medianBlur(x, 3),
        'Median 7x7': lambda x: cv2.medianBlur(x, 7),
        'Min 3x3 (Erode)': lambda x: cv2.erode(x, np.ones((3, 3)))
    }

    for n_type in noise_types:
        print(f"\nEvaluating Noise: {n_type.upper()}")
        noisy_img = add_noise(original, n_type)
        
        fig, axes = plt.subplots(2, 5, figsize=(22, 10))
        axes = axes.ravel()
        
        # Original & Noisy
        axes[0].imshow(original, cmap='gray'); axes[0].set_title("Original")
        axes[1].imshow(noisy_img, cmap='gray'); axes[1].set_title(f"Noisy ({n_type})")
        
        report_data = []
        
        for i, (f_name, f_func) in enumerate(filters.items()):
            start_t = time.perf_counter()
            restored = f_func(noisy_img)
            end_t = time.perf_counter()
            
            mse, psnr, ssim_val = calculate_metrics(original, restored)
            exec_time = (end_t - start_t) * 1000
            
            report_data.append([f_name, mse, psnr, ssim_val, exec_time])
            
            axes[i+2].imshow(restored, cmap='gray')
            axes[i+2].set_title(f"{f_name}\nPSNR: {psnr:.1f}dB")
            axes[i+2].axis('off')
        
        axes[-1].axis('off')
            
        plt.suptitle(f"Restoration Results for {n_type} Noise", fontsize=16)
        plt.tight_layout()
        plt.show()

        # Print Table
        print(f"{'Filter':<15} | {'MSE':<10} | {'PSNR':<10} | {'SSIM':<10} | {'Time (ms)':<10}")
        print("-" * 65)
        for d in report_data:
            print(f"{d[0]:<15} | {d[1]:<10.2f} | {d[2]:<10.2f} | {d[3]:<10.3f} | {d[4]:<10.3f}")

if __name__ == "__main__":
    run_evaluation(img_path="Lurus.jpeg")