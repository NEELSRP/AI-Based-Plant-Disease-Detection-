
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dataset location
DATASET_PATH = "dataset"

# Image size required by MobileNetV2
IMAGE_SIZE = (224, 224)

# Number of images processed at once
BATCH_SIZE = 32

# Prepare training and testing data
datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=42
)

validation_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=42
)

print("Disease classes:", train_data.class_indices)
print("Training images:", train_data.samples)
print("Validation images:", validation_data.samples)
