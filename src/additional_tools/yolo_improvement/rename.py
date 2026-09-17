import os
import shutil

# Base directories
image_base = "data/images/test"
label_base = "data/labels/test"


def flatten_and_prefix(base_dir):
    for root, dirs, files in os.walk(base_dir):
        # Skip the base directory itself
        if root == base_dir:
            continue

        parent_folder = os.path.basename(root)

        for f in files:
            old_path = os.path.join(root, f)

            # New filename: parentfolder_filename
            new_filename = f"{parent_folder}_{f}"
            new_path = os.path.join(base_dir, new_filename)

            # Move the file to the base dir
            # print(old_path, new_path)
            shutil.move(old_path, new_path)

        # Remove empty folder
        # if not os.listdir(root):
        #     os.rmdir(root)


# Flatten images and labels
flatten_and_prefix(image_base)
flatten_and_prefix(label_base)

print("Done! All files are flattened and prefixed.")
