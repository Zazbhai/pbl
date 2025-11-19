from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
import os
import numpy as np

# Paths
dataset_path = r'C:\Users\zgarm\OneDrive\Desktop\SIH\Cattle_Resized'
augmented_path = r'C:\Users\zgarm\OneDrive\Desktop\SIH\augmented_cattle'

if not os.path.exists(augmented_path):
    os.makedirs(augmented_path)

# Stronger augmentation setup
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    channel_shift_range=40.0,   # random RGB shifts
    fill_mode='nearest'
)

# Target images per class (balanced dataset)
TARGET_IMAGES = 2000   # You can set this based on GPU/memory

class_names = sorted(os.listdir(dataset_path))

for class_name in class_names:
    input_class_folder = os.path.join(dataset_path, class_name)
    output_class_folder = os.path.join(augmented_path, class_name)
    
    if not os.path.isdir(input_class_folder):
        continue
    
    if not os.path.exists(output_class_folder):
        os.makedirs(output_class_folder)

    # Count existing images
    existing_images = os.listdir(input_class_folder)
    num_original = len(existing_images)

    print(f"\n[INFO] Processing class '{class_name}' ({num_original} original images)")

    # Load all original images as seed
    images = []
    for fname in existing_images:
        img_path = os.path.join(input_class_folder, fname)
        try:
            img = load_img(img_path, target_size=(224, 224))
            img_array = img_to_array(img)
            images.append(img_array)
        except Exception as e:
            print(f"[WARNING] Skipped {fname} due to error: {e}")
    images = np.array(images)

    # Create generator
    generator = datagen.flow(
        images,
        batch_size=1,
        save_to_dir=output_class_folder,
        save_prefix='aug',
        save_format='jpeg'
    )

    # Number of images to generate
    total_needed = max(0, TARGET_IMAGES - num_original)
    print(f"--> Generating {total_needed} new images for balance...")

    generated = 0
    while generated < total_needed:
        next(generator)
        generated += 1

    print(f"[DONE] Total {generated} augmented images saved for '{class_name}'.")
