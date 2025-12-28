import cv2
import glob
import os

# Input and output folders
input_folder = "Original pics"
output_folder = "Grayscale"

# Make output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Process all JPG files
for img_path in glob.glob(f"{input_folder}/*.jpg"):
    # Read image in grayscale
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error reading: {img_path}")
        continue

    # Resize to 481x481
    img_resized = cv2.resize(img, (481, 481))

    # Build output filename
    filename = os.path.basename(img_path).replace(".jpg", ".pgm")
    save_path = f"{output_folder}/{filename}"

    # Save as PGM
    cv2.imwrite(save_path, img_resized)

    print(f"Converted: {save_path}")

print("\nDone! All images converted to 481x481 PGM.")
