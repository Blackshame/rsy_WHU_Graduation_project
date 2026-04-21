import os
import numpy as np

def compute_alpha_from_folders(train_dir):
    class_names = sorted(os.listdir(train_dir))
    class_counts = []

    print("Class distribution:")

    for cls in class_names:
        cls_path = os.path.join(train_dir, cls)
        if not os.path.isdir(cls_path):
            continue

        num_images = len([
            f for f in os.listdir(cls_path)
            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))
        ])

        class_counts.append(num_images)
        print(f"{cls}: {num_images}")

    class_counts = np.array(class_counts, dtype=np.float32)

    # 防止除0
    class_counts[class_counts == 0] = 1

    # ===== log 压缩 =====
    alpha = 1.0 / np.log(class_counts + 1.0)

    # ===== 归一化（推荐 mean，不是 sum）=====
    alpha = alpha / alpha.mean()

    print("\nAlpha (normalized):")
    print(alpha)

    return alpha


if __name__ == "__main__":
    train_dir = "dataset/train"  # 改成你的路径
    alpha = compute_alpha_from_folders(train_dir)

    # 输出成 python list（方便复制）
    print("\nCopy this into your code:")
    print(alpha.tolist())