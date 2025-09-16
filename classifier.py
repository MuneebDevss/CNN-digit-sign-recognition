# Step 1: Import Necessary Libraries
# ===================================
# We're importing all the tools we need for our project.
# TensorFlow and Keras for building the neural network.
# NumPy for numerical operations.
# Matplotlib and Seaborn for plotting graphs and images.
# Scikit-learn for splitting data and calculating performance metrics.
# os and cv2 for file and image handling.

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from itertools import cycle

# Step 2: Configure Hyperparameters & Settings
# ============================================
# This is your control panel! You can change these values to see how
# they affect the model's performance, as required by the assignment.

# --- Data and Model Parameters ---
IMG_HEIGHT = 100
IMG_WIDTH = 100
NUM_CLASSES = 10 # Digits 0-9
DATA_DIR = 'Dataset' # The folder with your dataset

# --- Training Hyperparameters ---
TEST_SIZE = 0.2          # Proportion of the dataset to use for testing (e.g., 20%)
RANDOM_STATE = 42        # Seed for reproducibility of train/test split
EPOCHS = 25              # Number of times to train on the entire dataset
BATCH_SIZE = 16          # Number of images to process in one go

# --- Model Design & Regularization Hyperparameters ---
LEARNING_RATE = 0.001    # Controls how much to change the model in response to the estimated error
DROPOUT_RATIO = 0.2      # The fraction of neurons to turn off during training to prevent overfitting
L2_LAMBDA = 0.001        # Lambda value for L2 regularization. Set to 0 to disable.
PATIENCE = 5             # Number of epochs with no improvement after which training will be stopped early

# Step 3: Load and Preprocess the Data
# =====================================
# Here, we load the images from their folders, resize them, convert them to
# grayscale, normalize the pixel values, and prepare the labels.

def load_data(data_dir):
    """Loads images and labels from the specified directory."""
    images = []
    labels = []
    # Loop through each folder (0 to 9)
    for label in range(NUM_CLASSES):
        folder_path = os.path.join(data_dir, str(label))
        if not os.path.isdir(folder_path):
            continue  # Skip if the folder does not exist
        for filename in os.listdir(folder_path):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                continue  # Skip non-image files
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                images.append(img)
                labels.append(label)
    return np.array(images), np.array(labels)

print("Loading data...")
X, y = load_data(DATA_DIR)
print(f"Data loaded successfully: {len(X)} images.")

# --- Preprocessing ---
# 1. Normalize the image data (scaling pixel values from 0-255 to 0-1)
#    This helps the network learn faster and more effectively.
X = X / 255.0

# 2. Reshape the data to include a channel dimension (for grayscale, it's 1)
#    Keras Conv2D layers expect a 4D tensor: (samples, height, width, channels)
X = X.reshape(-1, IMG_WIDTH, IMG_HEIGHT, 1)

# 3. One-Hot Encode the labels
#    Converts class vectors (integers) to a binary class matrix.
#    e.g., label '3' becomes [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
y = to_categorical(y, num_classes=NUM_CLASSES)

# --- Split data into Training and Testing sets ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# --- Visualize Sample Images ---
plt.figure(figsize=(10, 5))
plt.suptitle("Sample Images from the Dataset", fontsize=16)
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].reshape(IMG_WIDTH, IMG_HEIGHT), cmap='gray')
    plt.title(f"Digit: {np.argmax(y_train[i])}")
    plt.axis('off')
plt.show()


# Step 4: Design and Build the CNN Model
# =======================================
# This is where we define the architecture of our neural network.
# We'll stack convolutional, pooling, and dense layers.

model = Sequential([
    # Input Layer: A 2D convolutional layer
    # 32 filters, each 3x3 in size. 'relu' activation function.
    # L2 regularization is applied to the kernel to prevent overfitting.
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 1), kernel_regularizer=l2(L2_LAMBDA)),
    MaxPooling2D((2, 2)), # Reduces the spatial dimensions (downsampling)

    # Second Convolutional Block
    Conv2D(64, (3, 3), activation='relu', kernel_regularizer=l2(L2_LAMBDA)),
    MaxPooling2D((2, 2)),

    # Third Convolutional Block
    Conv2D(128, (3, 3), activation='relu', kernel_regularizer=l2(L2_LAMBDA)),
    MaxPooling2D((2, 2)),

    # Flatten the 3D feature maps into a 1D vector to feed into the dense layers
    Flatten(),

    # A fully connected (Dense) layer with 128 neurons
    Dense(128, activation='relu'),
    # Dropout layer: randomly sets input units to 0 during training to prevent overfitting.
    Dropout(DROPOUT_RATIO),

    # Output Layer: Dense layer with 10 neurons (one for each class)
    # 'softmax' activation gives a probability distribution over the 10 classes.
    Dense(NUM_CLASSES, activation='softmax')
])

# --- Compile the Model ---
# We configure the model for training.
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer,
              loss='categorical_crossentropy', # Best loss function for multi-class classification
              metrics=['accuracy'])

# --- Define Callbacks ---
# Early stopping will halt training if the validation loss doesn't improve for 'patience' epochs.
early_stopping = EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)

# Display the model's architecture
model.summary()


# Step 5: Train the Model
# ========================
# Now we fit the model to our training data and validate it on a portion of that data.

print("\nTraining the model...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2, # Use 20% of training data for validation
    callbacks=[early_stopping]
)
print("Model training complete.")


# Step 6: Evaluate the Model's Performance
# =========================================
# We evaluate our trained model on the unseen test data and visualize the results.

# --- Evaluate on Test Data ---
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

# --- Plot Training History (Accuracy and Loss) ---
plt.figure(figsize=(12, 5))

# Plot training & validation accuracy values
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('Model Accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

# Plot training & validation loss values
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Validation'], loc='upper left')

plt.tight_layout()
plt.show()

# --- Predictions and Detailed Metrics ---
# Get model predictions for the test set
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1) # Convert probabilities to class labels
y_true = np.argmax(y_test, axis=1)

# a. Confusion Matrix
# This shows how many times the model confused one class for another.
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(NUM_CLASSES), yticklabels=range(NUM_CLASSES))
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# b. Precision, Recall, F1-Score Report
# Provides a detailed breakdown of performance for each class.
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=[str(i) for i in range(NUM_CLASSES)]))

# c. AUC-ROC Curve (for multi-class)
# Area Under the Receiver Operating Characteristic Curve.
# A value closer to 1 means the model is better at distinguishing between classes.
fpr = dict()
tpr = dict()
roc_auc = dict()
for i in range(NUM_CLASSES):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot all ROC curves
plt.figure(figsize=(10, 8))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple', 'brown', 'pink', 'gray', 'olive'])
for i, color in zip(range(NUM_CLASSES), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label='ROC curve of class {0} (area = {1:0.2f})'
             ''.format(i, roc_auc[i]))

plt.plot([0, 1], [0, 1], 'k--', lw=2)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class Receiver Operating Characteristic (ROC)')
plt.legend(loc="lower right")
plt.show()