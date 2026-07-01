# Hyperparameters and paths — single source of truth for training

MODEL_NAME = "resnet18"
DATASET_NAME = "mohanty/PlantVillage"
DATASET_CONFIG = "color"          # image variant: color | grayscale | segmented
NUM_CLASSES = 38
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-3
SAMPLES_PER_CLASS = 200          # keep low for CPU; set None for full dataset
OUTPUT_DIR = "./backend/trained_model"
MLFLOW_EXPERIMENT = "resnet18-plant-disease"
TRAIN_SPLIT = 0.8                # 80 % train, 20 % val
RANDOM_SEED = 42
