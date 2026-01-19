from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

df = pd.read_csv("evaluation_featured.csv")

X = df.drop(["final_score","performance_band"], axis=1)
y = df["final_score"]

model = RandomForestRegressor(n_estimators=200, max_depth=10)

scores = cross_val_score(model, X, y, cv=5, scoring="neg_mean_absolute_error")
print("Cross-Validated MAE:", -scores.mean())

model.fit(X, y)

importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).head(10)
