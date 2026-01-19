import pandas as pd
import numpy as np

np.random.seed(42)
n = 2000

data = pd.DataFrame({
    "test_duration": np.random.randint(30, 120, n),
    "section1_score": np.random.randint(10, 50, n),
    "section2_score": np.random.randint(5, 40, n),
    "section3_score": np.random.randint(10, 45, n),
    "attempts": np.random.randint(1, 4, n),
    "difficulty_level": np.random.choice([0,1,2], n),  # 0 Easy, 1 Medium, 2 Hard
    "negative_marks": np.random.randint(0, 10, n),
    "past_avg_score": np.random.randint(20, 80, n)
})

# Feature logic to generate realistic final score
data["accuracy_rate"] = (
    (data["section1_score"] + data["section2_score"] + data["section3_score"])
    / (100 + data["negative_marks"])
)

data["final_score"] = (
    data["past_avg_score"] * 0.3 +
    data["accuracy_rate"] * 40 +
    (120 - data["test_duration"]) * 0.1 -
    data["difficulty_level"] * 2
)

data.to_csv("evaluation_data.csv", index=False)
print("Dataset Ready ✅")