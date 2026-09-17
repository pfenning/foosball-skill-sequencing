from ultralytics import YOLO
from tqdm import tqdm
import os
from PIL import Image


# TODO: Pfade stimmen so aktuell nicht!!
ROOT_PATH = "C:/Users/pfenning/PycharmProjects/foosball-skill-sequencing/src/foosball_skill_sequencing/_posthoc_processing/yolo_improvement" # update path
YAML_PATH = f"{ROOT_PATH}/data.yaml"  # TODO: Hier der Pfad stimmt nicht!
INIT_MODEL_PATH = f"{ROOT_PATH}/models/Yolo11n_V3.pt"
BEST_MODEL_PATH = f"{ROOT_PATH}/Yolo11n_V3/weights/best.pt"


init_model = YOLO(INIT_MODEL_PATH)

# INITIAL VALIDATION
metrics = init_model.val(split="test", data=YAML_PATH)

# Overall results
mp, mr, map50, map_05_95 = metrics.box.mean_results()

print("Performance on the test set:")
print(f"Mean Precision: {mp:.4f}")
print(f"Mean Recall: {mr:.4f}")
print(f"mAP50: {map50:.4f}")
print(f"mAP (0.5:0.95): {map_05_95:.4f}")

# IFNE TUNING
results = init_model.train(
    data=YAML_PATH,
    epochs=30,
    batch=6,
    imgsz=640,
    workers=2,
    # cache='ram',
    mosaic=1.0,
    # mixup=0.1,
    amp=False,
    exist_ok=True,
    patience=10,
    save=True,
    val=True,
    project=ROOT_PATH,
    name="Yolo11n_V3",     # Sub-folder for this specific run
    device=0,              # Use GPU (0)
    optimizer='auto'       # Automatically selects the best optimizer (AdamW/SGD)
)


# VALIDATE
best_model = YOLO(BEST_MODEL_PATH)

metrics = best_model.val(split="test", data=YAML_PATH)

# Overall results
mp, mr, map50, map_05_95 = metrics.box.mean_results()

print("Performance on the test set:")
print(f"Mean Precision: {mp:.4f}")
print(f"Mean Recall: {mr:.4f}")
print(f"mAP50: {map50:.4f}")
print(f"mAP (0.5:0.95): {map_05_95:.4f}")


# PREDICT
SOURCE_DIR = f"{ROOT_PATH}/data/images/test"
RESULTS_DIR = f"{ROOT_PATH}/predictions"


num_imgs = len([f for f in os.listdir(SOURCE_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))])
print(f"Predicting on {num_imgs} images...")

for i in tqdm(best_model.predict(
    source=SOURCE_DIR, 
    project=RESULTS_DIR, 
    name='best_model',
    stream=True,
    save=True
), total=num_imgs):
    continue

# COMPARE old vs fine tuned model
RESULTS_DIR = f"{ROOT_PATH}/predictions/comparison"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Optional: font for labeling
try:
    font = ImageFont.truetype("arial.ttf", 24)
except:
    font = ImageFont.load_default()

init_model = YOLO(INIT_MODEL_PATH)
best_model = YOLO(BEST_MODEL_PATH)

def draw_boxes(image: Image.Image, boxes, color, labels=None):
    """Draw YOLO boxes on a PIL image."""
    draw = ImageDraw.Draw(image)
    for i, box in enumerate(boxes):
        # YOLO box: .xyxy -> tensor [[x1, y1, x2, y2]]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        if labels is not None:
            draw.text((x1, y1 - 10), labels[i], fill=color, font=font)
    return image

# Process each test image
for img_file in tqdm(os.listdir(SOURCE_DIR)):
    if not img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
        continue

    img_path = os.path.join(SOURCE_DIR, img_file)

    # Open the original image
    img = Image.open(img_path).convert("RGB")

    # Predict with both models
    orig_pred = init_model.predict(source=img_path, save=False, verbose=False)[0]
    fine_pred = best_model.predict(source=img_path, save=False, verbose=False)[0]

    # Copy the original image for drawing
    orig_img = img.copy()
    fine_img = img.copy()

    # Draw boxes on each image
    orig_img = draw_boxes(orig_img, orig_pred.boxes, color="red")
    fine_img = draw_boxes(fine_img, fine_pred.boxes, color="green")

    # Add labels
    draw_orig = ImageDraw.Draw(orig_img)
    draw_orig.text((10, 10), "Original", fill="white", font=font)
    draw_fine = ImageDraw.Draw(fine_img)
    draw_fine.text((10, 10), "Fine-tuned", fill="white", font=font)

    # Combine side by side
    combined_width = orig_img.width + fine_img.width
    combined_height = max(orig_img.height, fine_img.height)
    combined_img = Image.new('RGB', (combined_width, combined_height))
    combined_img.paste(orig_img, (0, 0))
    combined_img.paste(fine_img, (orig_img.width, 0))

    # Save result
    combined_img.save(os.path.join(RESULTS_DIR, f"compare_{img_file}"))

print(f"Comparison images saved in {RESULTS_DIR}")