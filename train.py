import pandas as pd
from sklearn.linear_model import LogisticRegression
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load dataset
df = pd.read_csv(os.path.join(BASE_DIR, "soft_drink_sales.csv"))

# Feature engineering
df["is_coke"] = df["Company"].str.lower().str.contains("coca", na=False).astype(int)
df["category_length"] = df["Category"].astype(str).str.len()

X = df[["Units Sold", "Revenue", "Cost of Goods Sold", "is_coke", "category_length"]]
y = (df["Profit"] > 0).astype(int)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# Save model safely
MODEL_PATH = os.path.join(BASE_DIR, "profit_model.pkl")
joblib.dump(model, MODEL_PATH)

print("✅ Model saved successfully at:", MODEL_PATH)
