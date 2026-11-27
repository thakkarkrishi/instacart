
import joblib
import pandas as pd

from pathlib import Path

# ==========================================
# FOLDER PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best_model.pkl"

FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"

# Use feature_store.csv for initial testing.
# Change to prediction_data.csv for separate new data.

DATA_PATH = BASE_DIR / "feature_store.csv"


# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading trained model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model not found. Run train_model.py first."
    )

if not FEATURE_PATH.exists():
    raise FileNotFoundError(
        "Feature columns not found. Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

feature_columns = joblib.load(FEATURE_PATH)

print("Model Loaded Successfully!")


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading prediction dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

new_data = pd.read_csv(DATA_PATH)

print("Dataset Loaded Successfully!")

print("Dataset Shape:", new_data.shape)


# ==========================================
# PREPARE INPUT FEATURES
# ==========================================

print("\nPreparing prediction data...")

# Make a copy so the original dataset is unchanged.

X_new = new_data.copy()

# Remove target columns and identifiers.
# These columns must not be used as model inputs.

X_new = X_new.drop(
    columns=[
        "user_id",
        "product_id",
        "label",
        "reordered"
    ],
    errors="ignore"
)

# Check whether all training features exist.

missing_columns = [
    column
    for column in feature_columns
    if column not in X_new.columns
]

if missing_columns:

    raise ValueError(
        "Missing required features: "
        + str(missing_columns)
    )

# Use exactly the same feature columns and order
# as the model received during training.

X_new = X_new[feature_columns]

if X_new.isnull().any().any():

    raise ValueError(
        "Prediction data contains missing values."
    )

print("Input Features Prepared Successfully!")

print("Number of Features:", len(feature_columns))


# ==========================================
# MAKE PREDICTIONS
# ==========================================

print("\nMaking Predictions...")

predictions = model.predict(X_new)


# ==========================================
# PREDICTION PROBABILITIES
# ==========================================

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(X_new)

    class_labels = list(model.classes_)

    reordered_index = class_labels.index(1)

    reorder_probabilities = probabilities[
        :, reordered_index
    ]

else:

    reorder_probabilities = None


# ==========================================
# DISPLAY PREDICTION RESULTS
# ==========================================

print("\n========== PREDICTION RESULTS ==========")

for i, prediction in enumerate(predictions):

    print("\nRecord:", i + 1)

    if prediction == 1:

        print("Predicted Result: Reordered")

    else:

        print("Predicted Result: Not Reordered")

    if reorder_probabilities is not None:

        print(
            "Reorder Probability:",
            f"{reorder_probabilities[i] * 100:.2f}%"
        )


# ==========================================
# PREDICTION SUMMARY
# ==========================================

reordered_count = int((predictions == 1).sum())

not_reordered_count = int((predictions == 0).sum())

total_predictions = len(predictions)

print("\n========== PREDICTION SUMMARY ==========")

print("Total Predictions:", f"{total_predictions:,}")

print(
    "Predicted Reordered:",
    f"{reordered_count:,}"
)

print(
    "Predicted Not Reordered:",
    f"{not_reordered_count:,}"
)

if total_predictions > 0:

    print(
        "Reordered Percentage:",
        f"{reordered_count / total_predictions * 100:.2f}%"
    )

    print(
        "Not Reordered Percentage:",
        f"{not_reordered_count / total_predictions * 100:.2f}%"
    )

print("\n========== TESTING COMPLETED ==========")
