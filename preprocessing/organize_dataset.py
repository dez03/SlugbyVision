"""
Developed on Windows 10



"""

import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import random

def organize_dataset(
        labels_dir,
        images_dir,
        output_dir= 'datasets/slugby_vision_v1',
        train_ratio=0.8,
        random_seed=42
):
    """
    Organizing Label Studio's data into YOLOv8 compatible dataset structure with train and val splits

    Args:
        labels_dir: Path to directory containing YOLO formatted .txt files
        images_dir: Path to directory containing extracted frames from rugby game footage
        output_dir: Path to the output dataset directory.
        train_ratio: Proportion of the dataset to include in the train split.
        random_seed: Random seed for reproducibility.

    Returns:
        Path to the created dataset directory

    Raises:
        fileNotFoundError: If the labels or images directory does not exist.
        ValueError: If no matching image-label pairs are found.
    
    Example Usage:
        organize_dataset(
            labels_dir="label_studio_export/labels",
            images_dir="data/frames_to_label",
            output_dir="datasets/rugby_v1",
            train_ratio=0.8
        )
    """

    # converting string paths to path objects which makes manipulation easier
    labels_path = Path(labels_dir)
    images_path = Path(images_dir)
    output_path = Path(output_dir)

    # step 1: validate the input directories
    print("step 1: validating input directories...")

    if not labels_path.exists() or not images_path.exists():
        raise FileNotFoundError("Labels or images directory does not exist.")
    print("Input directories found: {labels_path}")

    
    # step 2: gather all label files and corresponding image files
    print("\nstep 2: gathering label and image files...")

    label_files = sorted(labels_path.glob("*.txt"))
    print(f"\nfound [len(label_files)] label files")

    # for each label file, check if the corresponding image file exists
    matched_pairs = []

    for label_file in  label_files:
        image_name = label_file.stem + ".jpg" #stem is = filename without suffix
        image_file = images_path / image_name






















        if image_file.exists():
            matched_pairs.append({
                'label': label_file,
                'image': image_file,
                'name': image_name
            })
        else:
            print(f"  ⚠ Warning: No image found for {label_file.name}")
    
    if len(matched_pairs) == 0:
        raise ValueError(
            "No matching image/label pairs found!\n"
            "Make sure:\n"
            "  1. Images are in the correct directory\n"
            "  2. Image and label filenames match (except extension)\n"
            "  3. Images are .jpg format"
        )
    
    print(f"  ✓ Found {len(matched_pairs)} complete image/label pairs")
    
    # =========================================================================
    # STEP 3: TRAIN/VALIDATION SPLIT
    # =========================================================================
    # Split data into training and validation sets
    # This is EXACTLY like train_test_split from sklearn that you know!
    #
    # Why split?
    # - Training set: Model learns patterns from this
    # - Validation set: Tests if model generalizes (prevents overfitting)
    #
    # In your ML class you did:
    #     X_train, X_test, y_train, y_test = train_test_split(X, y)
    # Here we're doing the same thing, just with images!
    
    print(f"\nStep 3: Splitting into train ({train_ratio:.0%}) and val ({1-train_ratio:.0%})...")
    
    # Set random seed for reproducibility
    # This means: run script multiple times = same split
    # Important for comparing different models!
    random.seed(random_seed)
    
    # Calculate split sizes
    n_total = len(matched_pairs)
    n_train = int(n_total * train_ratio)
    n_val = n_total - n_train
    
    # Handle edge case: very small datasets
    if n_val == 0 and n_total > 1:
        # If split would give 0 validation samples, force at least 1
        n_train = n_total - 1
        n_val = 1
        print(f"  ⚠ Very small dataset! Using {n_train} train, {n_val} val")
    
    # Randomly shuffle and split
    random.shuffle(matched_pairs)
    train_pairs = matched_pairs[:n_train]
    val_pairs = matched_pairs[n_train:]
    
    print(f"  ✓ Train set: {len(train_pairs)} images")
    print(f"  ✓ Validation set: {len(val_pairs)} images")
    
    # =========================================================================
    # STEP 4: CREATE OUTPUT DIRECTORY STRUCTURE
    # =========================================================================
    # Create the folder structure that YOLO expects:
    #
    # datasets/rugby_v1/
    # ├── images/
    # │   ├── train/    <- Training images go here
    # │   └── val/      <- Validation images go here
    # └── labels/
    #     ├── train/    <- Training labels go here
    #     └── val/      <- Validation labels go here
    
    print("\nStep 4: Creating output directory structure...")
    
    for split in ['train', 'val']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    print(f"  ✓ Created directory structure at: {output_path}")
    
    # =========================================================================
    # STEP 5: COPY FILES TO ORGANIZED STRUCTURE
    # =========================================================================
    # Copy each image and its corresponding label to the right place
    # Train images → datasets/rugby_v1/images/train/
    # Val images → datasets/rugby_v1/images/val/
    # Same for labels
    
    print("\nStep 5: Copying files to organized structure...")
    
    def copy_pairs(pairs, split_name):
        """Helper function to copy a set of image/label pairs"""
        for pair in pairs:
            # Copy image file
            src_image = pair['image']
            dst_image = output_path / 'images' / split_name / pair['name']
            shutil.copy2(src_image, dst_image)
            
            # Copy label file
            src_label = pair['label']
            label_name = pair['name'].replace('.jpg', '.txt')
            dst_label = output_path / 'labels' / split_name / label_name
            shutil.copy2(src_label, dst_label)
    
    # Copy training set
    copy_pairs(train_pairs, 'train')
    print(f"  ✓ Copied {len(train_pairs)} files to train/")
    
    # Copy validation set
    copy_pairs(val_pairs, 'val')
    print(f"  ✓ Copied {len(val_pairs)} files to val/")
    
    # =========================================================================
    # STEP 6: CREATE YAML CONFIGURATION FILE
    # =========================================================================
    # YOLO needs a config file telling it:
    # 1. Where is the dataset?
    # 2. Where are train/val folders?
    # 3. What classes exist?
    # 4. How many classes?
    #
    # This is like a "manifest" or "README" for the dataset
    
    print("\nStep 6: Creating YAML configuration file...")
    
    yaml_content = f"""# SLUGBY VISION - Rugby Player Detection Dataset
# Generated automatically by organize_dataset.py
# 
# This file tells YOLO where to find the training data
# and what classes to expect.

# Dataset root directory (absolute path)
path: {output_path.absolute()}

# Relative paths from 'path' to train/val images
train: images/train
val: images/val

# Class names (in order, starting from 0)
# Our model only detects one class: 'player'
names:
  0: player

# Number of classes
nc: 1

# Dataset statistics (for your reference):
# Total samples: {len(matched_pairs)}
# Training samples: {len(train_pairs)}
# Validation samples: {len(val_pairs)}
# Split ratio: {train_ratio:.1%} train, {1-train_ratio:.1%} val
# Random seed: {random_seed}
"""
    
    yaml_path = output_path / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"  ✓ Created config file: {yaml_path}")
    
    # =========================================================================
    # FINAL SUMMARY
    # =========================================================================
    print("\n" + "="*70)
    print("DATASET PREPARATION COMPLETE!")
    print("="*70)
    print(f"\nOrganized dataset location: {output_path.absolute()}")
    print(f"Configuration file: {yaml_path.absolute()}")
    print(f"\nDataset statistics:")
    print(f"  Total samples: {len(matched_pairs)}")
    print(f"  Training: {len(train_pairs)} ({len(train_pairs)/len(matched_pairs)*100:.1f}%)")
    print(f"  Validation: {len(val_pairs)} ({len(val_pairs)/len(matched_pairs)*100:.1f}%)")
    
    print(f"\n✅ Ready for training!")
    print(f"Next step: Run train_model.py to train YOLOv8 on this dataset")
    
    return output_path


# =============================================================================
# EDUCATIONAL NOTES - ML CONCEPTS IN THIS SCRIPT
# =============================================================================
"""
HOW THIS RELATES TO YOUR ML CLASS:
-----------------------------------

1. TRAIN/TEST SPLIT (from sklearn):
   Your class: train_test_split(X, y, test_size=0.2)
   This script: Splits images into 80% train, 20% validation
   Why: Same reason - measure generalization, prevent overfitting

2. RANDOM SEED:
   Your class: random_state=42 in train_test_split
   This script: random.seed(42) before shuffling
   Why: Reproducibility - same split every time

3. DATA PREPROCESSING:
   Your class: Scaling, normalization, encoding
   This script: Converting labels to YOLO format, organizing files
   Why: Model needs data in specific format

4. VALIDATION VS. TEST:
   - Validation: Used during training to tune hyperparameters
   - Test: Used once at the end for final evaluation
   - We're creating train/val split (test comes later with new games)

WHERE KNN/LINEAR REGRESSION DON'T FIT:
---------------------------------------

KNN (K-Nearest Neighbors):
✗ Can't handle high-dimensional image data (millions of pixels)
✗ Too slow (needs to compare every test image to all training images)
✗ Can't output variable numbers of bounding boxes

Linear Regression:
✗ Predicts single continuous value (y = mx + b)
✗ We need multiple bounding boxes per image
✗ Number of outputs varies per image (10 players? 20 players?)
✗ Can't learn hierarchical features from raw pixels

What YOLO Uses Instead:
✓ Convolutional Neural Networks (CNNs)
✓ Learns features automatically (no manual feature engineering)
✓ Can output variable-length predictions
✓ State-of-the-art for object detection

HOW TO EVALUATE THIS MODEL:
----------------------------

In your ML class you learned:
- Classification: Accuracy, Precision, Recall, F1-Score
- Regression: MSE, RMSE, R²

For object detection, we use:
- mAP (mean Average Precision): Like accuracy but for bounding boxes
- Precision: Of detected boxes, how many are correct?
- Recall: Of all actual objects, how many did we find?
- IoU (Intersection over Union): How well boxes overlap with ground truth

These are more complex but same conceptual idea as your ML class!
"""


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    """
    Main execution block.
    
    UPDATE THESE PATHS to match your project structure!
    """
    
    # =========================================================================
    # CONFIGURATION - UPDATE THESE PATHS
    # =========================================================================
    
    # Where did you export labels from Label Studio?
    LABELS_DIR = "label_studio_export/labels"
    
    # Where are your original image frames?
    IMAGES_DIR = "data/frames_to_label"
    
    # Where should organized dataset be saved?
    OUTPUT_DIR = "datasets/rugby_v1"
    
    # Train/validation split ratio (80/20 is standard)
    TRAIN_RATIO = 0.8
    
    # Random seed (for reproducibility)
    RANDOM_SEED = 42
    
    # =========================================================================
    # RUN ORGANIZATION
    # =========================================================================
    
    try:
        output_path = organize_dataset(
            labels_dir=LABELS_DIR,
            images_dir=IMAGES_DIR,
            output_dir=OUTPUT_DIR,
            train_ratio=TRAIN_RATIO,
            random_seed=RANDOM_SEED
        )
        
        print("\n" + "="*70)
        print("SUCCESS!")
        print("="*70)
        print(f"\nYour dataset is ready for training at:")
        print(f"  {output_path.absolute()}")
        print(f"\nNext steps:")
        print(f"  1. Review the organized files to make sure everything looks correct")
        print(f"  2. Run train_model.py to start training")
        print(f"  3. Monitor training metrics (we'll save plots automatically)")
        
    except Exception as e:
        print("\n" + "="*70)
        print("ERROR!")
        print("="*70)
        print(f"\n{str(e)}")
        print("\nDouble-check:")
        print("  1. Did you export from Label Studio?")
        print("  2. Did you unzip the export?")
        print("  3. Are the paths above correct?")
        print("  4. Do image filenames match label filenames?")


