import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("evaluation_featured.csv")

# Split features & target
X = df.drop(["final_score","performance_band"], axis=1)
y = df["final_score"]

# Create and train model
model = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
model.fit(X, y)

# Save model
joblib.dump(model, "evaluation_model.pkl")

print("Model trained and saved successfully ✅")
