import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# PARAMETERS
# =====================================
IMG_SIZE = 128
DATASET_PATH = "data/PetImages"
SAMPLES_PER_CLASS = 500   # increase later if system allows

# =====================================
# DATA LOADING FUNCTION
# =====================================
features = []
labels = []

def load_images(folder_path, label):
    count = 0
    for img_name in os.listdir(folder_path):
        if count >= SAMPLES_PER_CLASS:
            break

        # Only jpg files
        if not img_name.lower().endswith(".jpg"):
            continue

        img_path = os.path.join(folder_path, img_name)

        # Read image
        img = cv2.imread(img_path)

        # Skip corrupted images
        if img is None:
            continue

        try:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # HOG feature extraction
            hog_features = hog(
                gray,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features.append(hog_features)
            labels.append(label)
            count += 1

        except:
            continue

# =====================================
# LOAD DATA
# =====================================
print("Loading cat images...")
load_images(os.path.join(DATASET_PATH, "Cat"), 0)

print("Loading dog images...")
load_images(os.path.join(DATASET_PATH, "Dog"), 1)

print("Total images loaded:", len(features))

X = np.array(features)
y = np.array(labels)

# =====================================
# TRAIN-TEST SPLIT
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =====================================
# TRAIN SVM MODEL
# =====================================
print("Training SVM model...")
svm = SVC(kernel="linear", C=1)
svm.fit(X_train, y_train)

# =====================================
# MODEL EVALUATION
# =====================================
y_pred = svm.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))

# =====================================
# CONFUSION MATRIX
# =====================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=["Cat", "Dog"],
            yticklabels=["Cat", "Dog"],
            cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# =====================================
# SINGLE IMAGE PREDICTION
# =====================================
def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print("Invalid image path")
        return

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    prediction = svm.predict([hog_features])[0]
    label = "Dog 🐶" if prediction == 1 else "Cat 🐱"

    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(f"Prediction: {label}")
    plt.axis("off")
    plt.show()

# Example usage:
# predict_image("data/PetImages/Cat/10.jpg")
