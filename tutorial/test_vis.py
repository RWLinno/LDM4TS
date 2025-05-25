import os
import random
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

image_dir = "./image_visualization"

methods = ["seg", "gaf", "rp", "stft", "mtf", "wavelet", "mel"]

def main():
    for method in methods:
        method_images = [f for f in os.listdir(image_dir) if f.startswith(f"image_{method}_")]
        
        if len(method_images) <= 5:
            selected_images = method_images
        else:
            selected_images = random.sample(method_images, 5)
        
        plt.figure(figsize=(12, 3))
        
        for col_idx, img_file in enumerate(selected_images):
            img_path = os.path.join(image_dir, img_file)
            img = Image.open(img_path)
            img_array = np.array(img)
            
            plt.subplot(1, 5, col_idx + 1)
            plt.imshow(img_array)
            plt.axis('off')

        plt.tight_layout()
        plt.subplots_adjust(wspace=0.05)
        plt.savefig(f"trans_{method}.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
        plt.close()
        
        print(f"Saved transformation images for {method} to trans_{method}.png")

if __name__ == "__main__":
    main()