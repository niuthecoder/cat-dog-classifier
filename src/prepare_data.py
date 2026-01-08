import os
import shutil
import random

# Absolute base directory (cat&dog/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCE_DIR = os.path.join(BASE_DIR, "dataset")
TARGET_DIR = os.path.join(BASE_DIR, "data")
TRAIN_RATIO = 0.8

random.seed(42)

for cls in ["cats", "dogs"]:
    src_class_dir = os.path.join(SOURCE_DIR, cls)
    images = os.listdir(src_class_dir)
    random.shuffle(images)

    split_idx = int(len(images) * TRAIN_RATIO)
    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for split, split_imgs in [("train", train_imgs), ("val", val_imgs)]:
        target_dir = os.path.join(TARGET_DIR, split, cls)
        os.makedirs(target_dir, exist_ok=True)

        for img in split_imgs:
            shutil.copy(
                os.path.join(src_class_dir, img),
                os.path.join(target_dir, img)
            )

print("✅ Dataset split completed successfully")
