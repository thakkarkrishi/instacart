
import itertools
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# FOLDER PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "feature_store.csv"

GRAPH_DIR = BASE_DIR / "graphs"
MODEL_DIR = BASE_DIR / "models"

GRAPH_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("\n========== DATASET INFORMATION ==========")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:", df.isnull().sum().sum())

print("Duplicate Rows:", df.duplicated().sum())

if df.isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if "label" not in df.columns:
    raise ValueError("Target column 'label' not found.")

if "reordered" not in df.columns:
    raise ValueError("Column 'reordered' not found.")

# ==========================================
# CHECK TARGET COLUMNS
# ==========================================

print("\n========== TARGET COLUMN CHECK ==========")

if not df["label"].equals(df["reordered"]):
    raise ValueError(
        "'label' and 'reordered' are not identical. "
        "Check the dataset before training."
    )

print("label and reordered contain identical values.")
print("Using label as the target.")
print("Removing reordered from model inputs.")

# ==========================================
# EDA 1: REORDER DISTRIBUTION
# ==========================================

print("\n========== REORDER SUMMARY ==========")

label_counts = df["label"].value_counts()

not_reordered = int(label_counts.get(0, 0))
reordered = int(label_counts.get(1, 0))

total_records = not_reordered + reordered

if total_records == 0:
    raise ValueError("No records found in the target column.")

not_reordered_percentage = (
    not_reordered / total_records * 100
)

reordered_percentage = (
    reordered / total_records * 100
)

print("Total Records:", f"{total_records:,}")

print(
    "Not Reordered:",
    f"{not_reordered:,}",
    f"({not_reordered_percentage:.2f}%)"
)

print(
    "Reordered:",
    f"{reordered:,}",
    f"({reordered_percentage:.2f}%)"
)

plt.figure(figsize=(9, 5))

labels = ["Not Reordered", "Reordered"]

counts = [
    not_reordered,
    reordered
]

bars = plt.bar(labels, counts, width=0.5)

plt.title("Product Reorder Distribution")
plt.xlabel("Reorder Status")
plt.ylabel("Number of Records")

for bar, count in zip(bars, counts):

    percentage = count / total_records * 100

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{count:,}\n({percentage:.2f}%)",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "01_reorder_distribution.png",
    dpi=300
)

plt.show()

# ==========================================
# EDA 2: DATASET OVERVIEW
# ==========================================

overview = {
    "Total Records": len(df),
    "Total Columns": len(df.columns),
    "Missing Values": df.isnull().sum().sum(),
    "Duplicate Rows": df.duplicated().sum(),
    "Reordered": reordered,
    "Not Reordered": not_reordered
}

plt.figure(figsize=(10, 5))

bars = plt.bar(
    list(overview.keys()),
    list(overview.values())
)

plt.title("Dataset Overview")
plt.ylabel("Count")
plt.xticks(rotation=35, ha="right")

for bar, value in zip(bars, overview.values()):

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "02_dataset_overview.png",
    dpi=300
)

plt.show()

# ==========================================
# EDA 3: CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

plt.figure(figsize=(17, 13))

plt.imshow(
    correlation,
    cmap="coolwarm",
    aspect="auto",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90,
    fontsize=7
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns,
    fontsize=7
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "03_correlation_heatmap.png",
    dpi=300
)

plt.show()

# ==========================================
# EDA 4: TOP 10 PRODUCTS
# ==========================================

top_products = df["product_id"].value_counts().head(10)

plt.figure(figsize=(9, 5))

plt.bar(
    top_products.index.astype(str),
    top_products.values
)

plt.title("Top 10 Products")
plt.xlabel("Product ID")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "04_top_products.png",
    dpi=300
)

plt.show()

# ==========================================
# APRIORI ALGORITHM
# ==========================================

print("\n========== APRIORI ALGORITHM ==========")

# This dataset does not contain order_id.
# Therefore, associations are based on products
# associated with the same user, not the same order.

top_product_ids = (
    df["product_id"]
    .value_counts()
    .head(30)
    .index
    .tolist()
)

user_codes, unique_users = pd.factorize(df["user_id"])

number_of_users = len(unique_users)

product_masks = {}

for product_id, user_code in zip(
    df["product_id"].to_numpy(),
    user_codes
):

    if product_id not in top_product_ids:
        continue

    if product_id not in product_masks:
        product_masks[product_id] = 0

    product_masks[product_id] |= (1 << int(user_code))


def calculate_support(items):

    mask = product_masks[items[0]]

    for item in items[1:]:
        mask &= product_masks[item]

    return mask.bit_count() / number_of_users


min_support = 0.01
min_confidence = 0.10

frequent_itemsets = {}
support_values = {}

# Frequent single products

for product_id in top_product_ids:

    if product_id not in product_masks:
        continue

    support = calculate_support((product_id,))

    if support >= min_support:

        frequent_itemsets[(product_id,)] = support
        support_values[(product_id,)] = support


frequent_products = [
    itemset[0]
    for itemset in frequent_itemsets
]

# Frequent pairs and triples

for size in [2, 3]:

    for combination in itertools.combinations(
        frequent_products,
        size
    ):

        support = calculate_support(combination)

        if support >= min_support:

            frequent_itemsets[combination] = support
            support_values[combination] = support


# Generate association rules

rules = []

for itemset, support in frequent_itemsets.items():

    if len(itemset) < 2:
        continue

    for size in range(1, len(itemset)):

        for antecedent in itertools.combinations(
            itemset,
            size
        ):

            consequent = tuple(
                item for item in itemset
                if item not in antecedent
            )

            antecedent_support = support_values.get(
                antecedent
            )

            if not antecedent_support:
                continue

            confidence = support / antecedent_support

            if confidence >= min_confidence:

                rules.append({
                    "Antecedent": str(antecedent),
                    "Consequent": str(consequent),
                    "Support": support,
                    "Confidence": confidence
                })


rules_df = pd.DataFrame(rules)

if not rules_df.empty:

    rules_df = rules_df.sort_values(
        by="Confidence",
        ascending=False
    )

    rules_df.to_csv(
        BASE_DIR / "apriori_rules.csv",
        index=False
    )

    print("\nTop Association Rules:")
    print(rules_df.head(10))

else:

    print("No association rules found.")

# ==========================================
# CLASSIFICATION DATA PREPARATION
# ==========================================

print("\n========== CLASSIFICATION ==========")

# Make a separate copy for model training.
# The original df remains unchanged.

model_df = df.copy()

# Remove the duplicate target column.

model_df = model_df.drop(
    columns=["reordered"]
)

# Separate the target.

y = model_df["label"]

# Remove target and identifier columns from inputs.

X = model_df.drop(
    columns=["label", "user_id", "product_id"],
    errors="ignore"
)

feature_columns = X.columns.tolist()

print("\nInput Features:", X.shape)
print("Target Shape:", y.shape)

print("\nFeatures Used:")
print(feature_columns)

print("\nTarget Distribution:")
print(y.value_counts())

# Check that all features are numeric.

if not all(
    pd.api.types.is_numeric_dtype(dtype)
    for dtype in X.dtypes
):
    raise ValueError("All model features must be numeric.")

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ==========================================
# CLASSIFICATION MODELS
# ==========================================

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

# ==========================================
# MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df)

results_df.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

plt.figure(figsize=(9, 5))

x = np.arange(len(results_df))
width = 0.18

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

for i, metric in enumerate(metrics):

    plt.bar(
        x + i * width,
        results_df[metric],
        width,
        label=metric
    )

plt.xticks(
    x + width * 1.5,
    results_df["Model"]
)

plt.ylim(0, 1)

plt.ylabel("Score")
plt.title("Model Performance Comparison")

plt.legend()

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "05_model_comparison.png",
    dpi=300
)

plt.show()

# ==========================================
# SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)

# ==========================================
# CONFUSION MATRIX
# ==========================================

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Reordered", "Reordered"]
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Best Model Confusion Matrix")

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "06_confusion_matrix.png",
    dpi=300
)

plt.show()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

if best_model_name == "Random Forest":

    importance = best_model.feature_importances_

else:

    importance = np.abs(
        best_model.named_steps["model"].coef_[0]
    )

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance_df.head(15))

top_features = importance_df.head(15)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 15 Important Features")
plt.xlabel("Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    GRAPH_DIR / "07_feature_importance.png",
    dpi=300
)

plt.show()

# ==========================================
# SAVE BEST MODEL
# ==========================================

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

joblib.dump(
    feature_columns,
    MODEL_DIR / "feature_columns.pkl"
)

print("\n========== MODEL SAVED ==========")

print("Best Model:", best_model_name)

print("Model Saved:", MODEL_DIR / "best_model.pkl")

print(
    "Features Saved:",
    MODEL_DIR / "feature_columns.pkl"
)

print("\n========== PROJECT COMPLETED ==========")
