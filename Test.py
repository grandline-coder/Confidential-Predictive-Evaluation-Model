import joblib
import pandas as pd

def predict_candidate(data_dict):
    model = joblib.load("evaluation_model.pkl")
    df = pd.DataFrame([data_dict])
    return model.predict(df)[0]

sample = {
"test_duration":60,
"section1_score":40,
"section2_score":30,
"section3_score":35,
"attempts":1,
"difficulty_level":1,
"negative_marks":2,
"past_avg_score":70,
"accuracy_rate":0.9,
"score_per_min":1.2,
"total_section_score":105,
"penalty_impact":1,
"adjusted_score":104,
"consistency_index":5
}

print("Predicted Score:", predict_candidate(sample))
