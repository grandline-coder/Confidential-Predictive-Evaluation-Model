import pandas as pd

df = pd.read_csv("evaluation_data.csv")

df["score_per_min"] = df["final_score"] / df["test_duration"]
df["total_section_score"] = df["section1_score"] + df["section2_score"] + df["section3_score"]
df["penalty_impact"] = df["negative_marks"] * 0.5
df["adjusted_score"] = df["total_section_score"] - df["penalty_impact"]
df["consistency_index"] = abs(df["past_avg_score"] - df["final_score"])

# Performance band (classification target)
df["performance_band"] = pd.cut(
    df["final_score"],
    bins=[-100,40,70,150],
    labels=["Low","Medium","High"]
)

df.to_csv("evaluation_featured.csv", index=False)
print("Feature Engineering Done ✅")
