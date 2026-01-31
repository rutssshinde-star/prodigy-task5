import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tqdm import tqdm

# =============================
# DATASET PATH 
# =============================
DATASET_PATH = "food-101/food-101/images"

# =============================
# AUTO-DETECT ALL CLASSES
# =============================
CLASSES = [
    cls for cls in os.listdir(DATASET_PATH)
    if os.path.isdir(os.path.join(DATASET_PATH, cls))
]

print(f"Total classes found: {len(CLASSES)}")

# =============================
# SETTINGS (SAFE FOR LAPTOP)
# =============================
IMG_SIZE = 64
SAMPLES_PER_CLASS = 100   # DO NOT increase unless you have high RAM

X = []
y = []

print("Loading dataset...")

# =============================
# LOAD IMAGES
# =============================
for label, food in enumerate(CLASSES):
    folder = os.path.join(DATASET_PATH, food)

    images = os.listdir(folder)
    images = images[:SAMPLES_PER_CLASS]

    for img_name in tqdm(images, desc=f"Loading {food}"):
        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.flatten()

        X.append(img)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("Dataset loaded")
print("Total images:", len(X))

# =============================
# TRAIN / TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =============================
# TRAIN MODEL
# =============================
print("Training SVM model...")
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# =============================
# TEST MODEL
# =============================
print("Testing model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
