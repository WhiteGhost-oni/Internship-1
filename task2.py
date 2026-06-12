import pandas as pd
from math import sqrt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
)
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import joblib

dataset = pd.read_csv("social-media-labelled.csv")

data = dataset[["visit_score", "spending_rank"]]
target = dataset["label"]

x_train, x_test, y_train, y_test = train_test_split(
    data,
    target,
    test_size=0.2,
    random_state=42
)

# Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    criterion="entropy",
    random_state=42
)

trained_model = model.fit(x_train, y_train)

joblib.dump(trained_model, "social_model.pkl")

y_pred = trained_model.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")
mae = mean_absolute_error(y_test.astype("category").cat.codes,
                          pd.Series(y_pred).astype("category").cat.codes)
mse = mean_squared_error(y_test.astype("category").cat.codes,
                         pd.Series(y_pred).astype("category").cat.codes)
rmse = sqrt(mse)
r2 = r2_score(y_test.astype("category").cat.codes,
              pd.Series(y_pred).astype("category").cat.codes)


ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

print("\nModel Evaluation Metrics")
print("-" * 40)

print(f"Accuracy Score  : {accuracy:.4f}")
print(f"Precision Score : {precision:.4f}")
print(f"Recall Score    : {recall:.4f}")
print(f"F1 Score        : {f1:.4f}")
print(f"MAE             : {mae:.4f}")
print(f"MSE             : {mse:.4f}")
print(f"RMSE            : {rmse:.4f}")
print(f"R² Score        : {r2:.4f}")

plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nSample Predictions")
print("-" * 60)

sample_count = min(10, len(y_test))

sample_predictions_df = pd.DataFrame({
    "Actual": y_test.iloc[:sample_count].values,
    "Predicted": y_pred[:sample_count],
})

print(sample_predictions_df.to_string(index=False))

feature_importance = trained_model.feature_importances_
feature_names = data.columns

plt.figure(figsize=(6,4))
plt.bar(feature_names, feature_importance)

plt.title("Random Forest Feature Importance")
plt.xlabel("Feature Name")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()