import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# File paths
FEATURE_FILE = "features/mfcc_features.csv"
MODEL_FILE = "models/rf_genre_classifier.joblib"

# Load data
print("🎵 Loading extracted features...")
df = pd.read_csv("C:\\Users\\prakh\\PycharmProjects\\PythonProject2\\utils\\features\\mfcc_features.csv")

X = df.drop(columns=["label"]).values
y = df["label"].values

# Split data
print("✂️ Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
print("🚀 Training Random Forest Classifier...")
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# Evaluate
print("📊 Evaluating model...")
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(10, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
plt.title("🎧 Genre Classification Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# Save model
Path("models").mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_FILE)
print(f"💾 Model saved successfully at: {MODEL_FILE}")
