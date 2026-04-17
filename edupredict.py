"""
EduPredict — Student Performance Predictor
==========================================
Predicts student academic outcomes (pass/fail + grade range) from attendance,
assignment scores, parental education, and study hours.

Run:  python edupredict.py          # trains model + launches Flask app
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import classification_report, mean_absolute_error, confusion_matrix
import pickle, os

from flask import Flask, request, jsonify, render_template_string

# ─────────────────────────────────────────────
#  1.  GENERATE SYNTHETIC DATASET
# ─────────────────────────────────────────────
np.random.seed(42)
N = 1000

parental_edu_levels = ["none", "high school", "some college", "bachelor's", "master's"]
edu_score_boost     = {"none": 0, "high school": 3, "some college": 6,
                       "bachelor's": 10, "master's": 13}

attendance  = np.clip(np.random.normal(75, 15, N), 0, 100)
study_hours = np.clip(np.random.normal(5, 2, N), 0, 12)
assignments = np.clip(np.random.normal(70, 15, N), 0, 100)
parental    = np.random.choice(parental_edu_levels, N)
boost       = np.array([edu_score_boost[p] for p in parental])

# Final grade: weighted combination + noise
final_grade = (
    0.35 * attendance +
    0.30 * assignments +
    0.20 * study_hours * 8 +   # scale to ~0-100
    0.15 * boost * 5 +
    np.random.normal(0, 5, N)
)
final_grade = np.clip(final_grade, 0, 100)
passed      = (final_grade >= 50).astype(int)

df = pd.DataFrame({
    "attendance":       attendance,
    "study_hours":      study_hours,
    "assignment_score": assignments,
    "parental_edu":     parental,
    "final_grade":      final_grade,
    "passed":           passed,
})

# Introduce ~5% missing values to make imputation realistic
for col in ["attendance", "study_hours", "assignment_score"]:
    mask = np.random.rand(N) < 0.05
    df.loc[mask, col] = np.nan

print(f"Dataset: {N} students | Pass rate: {passed.mean():.1%}")


# ─────────────────────────────────────────────
#  2.  PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
numeric_features     = ["attendance", "study_hours", "assignment_score"]
categorical_features = ["parental_edu"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  MinMaxScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(categories=[parental_edu_levels])),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline,     numeric_features),
    ("cat", categorical_pipeline, categorical_features),
])

X = df[numeric_features + categorical_features]
y_cls = df["passed"]
y_reg = df["final_grade"]

X_train, X_test, yc_train, yc_test, yr_train, yr_test = train_test_split(
    X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
)


# ─────────────────────────────────────────────
#  3.  TRAIN MODELS
# ─────────────────────────────────────────────

# 3a. Classifier  →  pass / fail
clf_pipeline = Pipeline([
    ("prep",  preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
clf_pipeline.fit(X_train, yc_train)
yc_pred = clf_pipeline.predict(X_test)
print("\n── Classification Report (Pass/Fail) ──")
print(classification_report(yc_test, yc_pred, target_names=["Fail", "Pass"]))
print("Confusion Matrix:\n", confusion_matrix(yc_test, yc_pred))

# 3b. Regressor   →  predicted final grade
reg_pipeline = Pipeline([
    ("prep",  preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, random_state=42)),
])
reg_pipeline.fit(X_train, yr_train)
yr_pred = reg_pipeline.predict(X_test)
mae = mean_absolute_error(yr_test, yr_pred)
print(f"\n── Regressor MAE: {mae:.2f} marks ──\n")

# 3c. Confidence scores via RandomForestClassifier (gives predict_proba)
rfc_pipeline = Pipeline([
    ("prep",  preprocessor),
    ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
])
rfc_pipeline.fit(X_train, yc_train)

# Save models
with open("clf_model.pkl", "wb") as f: pickle.dump(clf_pipeline, f)
with open("reg_model.pkl", "wb") as f: pickle.dump(reg_pipeline, f)
with open("rfc_model.pkl", "wb") as f: pickle.dump(rfc_pipeline, f)
print("Models saved.")


# ─────────────────────────────────────────────
#  4.  FLASK WEB APP
# ─────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>EduPredict — Student Performance Predictor</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', sans-serif; background: #f0f4f8; display: flex;
           justify-content: center; padding: 40px 16px; }
    .card { background: #fff; border-radius: 12px; padding: 36px 40px;
            width: 100%; max-width: 520px; box-shadow: 0 4px 20px rgba(0,0,0,0.09); }
    h1 { font-size: 1.5rem; color: #1a202c; margin-bottom: 4px; }
    p.sub { font-size: 0.88rem; color: #718096; margin-bottom: 28px; }
    label { display: block; font-size: 0.85rem; font-weight: 600;
            color: #4a5568; margin-bottom: 5px; }
    input, select { width: 100%; padding: 10px 14px; border: 1.5px solid #e2e8f0;
                    border-radius: 8px; font-size: 0.95rem; margin-bottom: 18px;
                    transition: border 0.2s; }
    input:focus, select:focus { outline: none; border-color: #667eea; }
    button { width: 100%; padding: 12px; background: #667eea; color: #fff;
             border: none; border-radius: 8px; font-size: 1rem; font-weight: 600;
             cursor: pointer; transition: background 0.2s; }
    button:hover { background: #5a67d8; }
    .result { margin-top: 26px; padding: 20px; border-radius: 10px;
              background: #ebf8ff; border-left: 4px solid #3182ce; display: none; }
    .result.fail { background: #fff5f5; border-color: #e53e3e; }
    .result h2 { font-size: 1.1rem; margin-bottom: 8px; color: #2d3748; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 20px;
             font-size: 0.82rem; font-weight: 700; margin-left: 8px; }
    .badge.pass { background: #c6f6d5; color: #276749; }
    .badge.fail { background: #fed7d7; color: #9b2c2c; }
    .metric { font-size: 0.88rem; color: #4a5568; margin-top: 6px; }
  </style>
</head>
<body>
<div class="card">
  <h1>📚 EduPredict</h1>
  <p class="sub">Predict a student's academic outcome from key indicators.</p>

  <label>Attendance (%)</label>
  <input type="number" id="attendance" min="0" max="100" placeholder="e.g. 78" />

  <label>Study Hours per Day</label>
  <input type="number" id="study_hours" min="0" max="12" step="0.5" placeholder="e.g. 4.5" />

  <label>Assignment Score (%)</label>
  <input type="number" id="assignment_score" min="0" max="100" placeholder="e.g. 65" />

  <label>Parental Education Level</label>
  <select id="parental_edu">
    <option value="none">None</option>
    <option value="high school">High School</option>
    <option value="some college">Some College</option>
    <option value="bachelor's">Bachelor's</option>
    <option value="master's">Master's</option>
  </select>

  <button onclick="predict()">Predict Performance</button>

  <div class="result" id="result">
    <h2 id="verdict"></h2>
    <div class="metric" id="grade_line"></div>
    <div class="metric" id="conf_line"></div>
  </div>
</div>

<script>
async function predict() {
  const payload = {
    attendance:       parseFloat(document.getElementById("attendance").value),
    study_hours:      parseFloat(document.getElementById("study_hours").value),
    assignment_score: parseFloat(document.getElementById("assignment_score").value),
    parental_edu:     document.getElementById("parental_edu").value,
  };
  const res  = await fetch("/predict", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify(payload)
  });
  const data = await res.json();
  const box  = document.getElementById("result");
  box.style.display = "block";
  box.className = "result " + (data.passed ? "" : "fail");
  const badge = `<span class="badge ${data.passed ? 'pass':'fail'}">${data.passed ? 'PASS':'FAIL'}</span>`;
  document.getElementById("verdict").innerHTML    = `Prediction: ${badge}`;
  document.getElementById("grade_line").innerHTML = `Estimated Final Grade: <b>${data.predicted_grade}/100</b> (${data.grade_band})`;
  document.getElementById("conf_line").innerHTML  = `Model Confidence: <b>${data.confidence}%</b>`;
}
</script>
</body>
</html>
"""

app = Flask(__name__)

# Load models
with open("clf_model.pkl", "rb") as f: clf = pickle.load(f)
with open("reg_model.pkl", "rb") as f: reg = pickle.load(f)
with open("rfc_model.pkl", "rb") as f: rfc = pickle.load(f)

def grade_band(score):
    if score >= 85: return "A (Distinction)"
    if score >= 70: return "B (Merit)"
    if score >= 50: return "C (Pass)"
    return "F (Fail)"

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    df_input = pd.DataFrame([{
        "attendance":       data.get("attendance", 75),
        "study_hours":      data.get("study_hours", 5),
        "assignment_score": data.get("assignment_score", 70),
        "parental_edu":     data.get("parental_edu", "high school"),
    }])

    passed          = int(clf.predict(df_input)[0])
    predicted_grade = float(np.clip(reg.predict(df_input)[0], 0, 100))
    proba           = rfc.predict_proba(df_input)[0]
    confidence      = round(float(proba[passed]) * 100, 1)

    return jsonify({
        "passed":          bool(passed),
        "predicted_grade": round(predicted_grade, 1),
        "grade_band":      grade_band(predicted_grade),
        "confidence":      confidence,
    })

if __name__ == "__main__":
    print("\n🚀  Starting EduPredict Flask app at http://127.0.0.1:5000\n")
    app.run(debug=True)
