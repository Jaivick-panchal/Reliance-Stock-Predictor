import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Load the data we already have
df = pd.read_csv("reliance_stock_data.csv")

# Convert Date to datetime
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date")

# Create TARGET column — 1 if price went UP next day, 0 if DOWN
df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)

# Features we'll use to predict
features = ["Close", "MA_20", "MA_50", "Daily_Return", "Volume"]

# Drop last row (no target for it)
df = df.dropna()

X = df[features]
y = df["Target"]

print("Dataset shape:", X.shape)
print("Up days:", y.sum(), "| Down days:", (y==0).sum())

# Split data — 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Build the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=["DOWN", "UP"]))

# Which features matter most?
importances = model.feature_importances_
feature_names = features

plt.figure(figsize=(10, 5))
plt.barh(feature_names, importances, color="steelblue")
plt.title("Feature Importance — What Drives the Prediction?", fontsize=14)
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("05_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nFeature Importance:")
for name, score in zip(feature_names, importances):
    print(f"{name}: {score:.3f}")