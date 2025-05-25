import os
import random
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

# 图像文件夹路径
image_dir = "image_visualization"

# 定义转换方法列表
methods = ["seg", "gaf", "rp", "stft", "mtf", "wavelet", "mel"]

def main():
    # 为每种方法创建单独的图
    for method in methods:
        # 收集该方法的所有图像
        method_images = [f for f in os.listdir(image_dir) if f.startswith(f"image_{method}_")]
        
        # 如果图像数量不足5张，使用所有可用图像
        if len(method_images) <= 5:
            selected_images = method_images
        else:
            # 随机选择5张图像
            selected_images = random.sample(method_images, 5)
        
        # 创建新图像
        plt.figure(figsize=(12, 3))
        
        # 显示所选图像
        for col_idx, img_file in enumerate(selected_images):
            img_path = os.path.join(image_dir, img_file)
            img = Image.open(img_path)
            img_array = np.array(img)
            
            # 创建子图并显示图像，不带轴和标签
            plt.subplot(1, 5, col_idx + 1)
            plt.imshow(img_array)
            plt.axis('off')
        
        # 调整和保存
        plt.tight_layout()
        plt.subplots_adjust(wspace=0.05)
        plt.savefig(f"transformation_{method}.png", bbox_inches='tight', pad_inches=0.1, dpi=300)
        plt.close()  # 关闭当前图表以释放内存
        
        print(f"方法 {method} 的图像已保存为 transformation_{method}.png")

if __name__ == "__main__":
    main()