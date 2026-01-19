from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, accuracy_score
import pandas as pd

df = pd.read_csv("evaluation_featured.csv")

X = df.drop(["final_score","performance_band"], axis=1)
y_reg = df["final_score"]
y_clf = df["performance_band"]

X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)

reg = RandomForestRegressor(n_estimators=200, max_depth=10)
clf = RandomForestClassifier(n_estimators=200, max_depth=10)

reg.fit(X_train, y_train_reg)
clf.fit(X_train, y_train_clf)

pred_reg = reg.predict(X_test)
pred_clf = clf.predict(X_test)

print("MAE:", mean_absolute_error(y_test_reg, pred_reg))
print("Classification Accuracy:", accuracy_score(y_test_clf, pred_clf))
