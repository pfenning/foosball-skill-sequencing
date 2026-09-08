import os
import random
import shutil

random.seed(42)  # for reproducibility

# Paths
image_dir = "data/images/train"
label_dir = "data/labels/train"

recordings = [f for f in os.listdir(image_dir)]

# Create new folders
for split in ["train", "val", "test"]:
    os.makedirs(f"data/images/{split}", exist_ok=True)
    os.makedirs(f"data/labels/{split}", exist_ok=True)

    for rec_name in recordings:
        os.makedirs(f"data/images/{split}/{rec_name}", exist_ok=True)
        os.makedirs(f"data/labels/{split}/{rec_name}", exist_ok=True)

# List all images
img_paths = []

for rec_name in recordings:
    rec_path = f"{image_dir}/{rec_name}"
    # print(rec_path)
    img_paths += [
        f"{rec_name}/{img}"
        for img in os.listdir(rec_path)
        if img.endswith((".jpg", ".png", ".jpeg"))
    ]


random.shuffle(img_paths)

n_total = len(img_paths)
n_val = max(1, int(0.1 * n_total))  # 10% validation
n_test = max(1, int(0.1 * n_total))  # 10% test

val_images = img_paths[:n_val]
test_images = img_paths[n_val : n_val + n_test]
train_images = img_paths[n_val + n_test :]

# # Move files
for img_list, split in zip(
    [train_images, val_images, test_images], ["train", "val", "test"]
):
    if split == "train":
        continue
    for img in img_list:
        label_file = os.path.splitext(img)[0] + ".txt"
        # print(os.path.join(image_dir, img), f"data/images/{split}/{img}", label_file)
        shutil.move(os.path.join(image_dir, img), f"data/images/{split}/{img}")
        shutil.move(
            os.path.join(label_dir, label_file), f"data/labels/{split}/{label_file}"
        )
