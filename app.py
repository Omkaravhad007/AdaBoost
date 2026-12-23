import os
import pickle

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Adaboost.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name, label, min, max, step, example value
NUMBERS = [
    ("Age", "Age (years)", 1, 120, 1, 50),
    ("RestingBP", "Resting blood pressure (mm Hg)", 50, 250, 1, 120),
    ("Cholesterol", "Cholesterol (mg/dL)", 50, 700, 1, 220),
    ("MaxHR", "Maximum heart rate", 50, 230, 1, 140),
    ("Oldpeak", "Oldpeak (ST depression)", -3, 7, 0.1, 1.0),
]

# These codes assume LabelEncoder (alphabetical order) was used in training.
CHOICES = [
    ("Gender", "Gender", [(1, "Male"), (0, "Female")]),
    ("ChestPainType", "Chest pain type", [(0, "Asymptomatic"), (1, "Atypical angina"),
                                          (2, "Non-anginal pain"), (3, "Typical angina")]),
    ("FastingBS", "Fasting blood sugar over 120 mg/dL", [(0, "No"), (1, "Yes")]),
    ("RestingECG", "Resting ECG", [(1, "Normal"), (2, "ST-T abnormality"),
                                   (0, "Left ventricular hypertrophy")]),
    ("ExerciseAngina", "Chest pain during exercise", [(0, "No"), (1, "Yes")]),
    ("ST_Slope", "ST slope", [(2, "Up"), (1, "Flat"), (0, "Down")]),
]

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart disease risk check</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box}
body{margin:0;font-family:Sora,sans-serif;background:#10233f;color:#10233f}
.wrap{max-width:1100px;margin:auto;padding:32px 18px;display:grid;grid-template-columns:1fr 1.6fr;gap:32px}
aside{color:#fff}
h1{font-size:clamp(2rem,4vw,3.2rem);line-height:1.1;margin:0 0 16px}
aside p{color:#c5d3ea;line-height:1.7}
svg{width:100%;margin:12px 0}
polyline{fill:none;stroke:#ff4d6d;stroke-width:3;stroke-dasharray:700;animation:beat 3s linear infinite}
@keyframes beat{from{stroke-dashoffset:700}to{stroke-dashoffset:0}}
@media (prefers-reduced-motion:reduce){polyline{animation:none}}
main{background:#f5f8ff;border-radius:22px;padding:28px}
form{display:grid;grid-template-columns:1fr 1fr;gap:16px}
label{font-size:.82rem;font-weight:600;display:block}
input,select{width:100%;margin-top:6px;padding:12px;border:2px solid #d5deef;border-radius:10px;font:inherit;background:#fff}
input:focus,select:focus,button:focus-visible{outline:3px solid #ffb703;border-color:#10233f}
button{grid-column:1/-1;padding:16px;border:0;border-radius:12px;background:#e5254a;color:#fff;font:800 1rem Sora,sans-serif;cursor:pointer}
button:hover{background:#c4163a}
.result{padding:20px;border-radius:14px;margin-bottom:22px}
.high{background:#ffe0e6;border-left:8px solid #e5254a}
.low{background:#dcf7ea;border-left:8px solid #13945f}
.result h2{margin:0 0 8px}
@media (max-width:760px){.wrap{grid-template-columns:1fr}form{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="wrap">
  <aside>
    <h1>Heart disease risk check</h1>
    <svg viewBox="0 0 320 90" aria-hidden="true"><polyline points="0,50 60,50 75,38 90,50 112,50 125,62 142,8 160,82 175,50 215,50 235,32 255,50 320,50"/></svg>
    <p>Enter the patient details to get a prediction from an AdaBoost model.</p>
    <p>This is a learning project, not a medical diagnosis. See a doctor about any health concern, and get emergency care for chest pain.</p>
  </aside>
  <main>
    {% if error %}<div class="result high" role="alert">{{ error }}</div>{% endif %}
    {% if result %}
    <div class="result {{ result.kind }}" role="status">
      <h2>{{ result.title }}</h2>
      <div>Model score for heart disease: {{ result.score }}%</div>
    </div>
    {% endif %}
    <form method="post">
      {% for name, label, lo, hi, step, default in numbers %}
      <label>{{ label }}
        <input type="number" name="{{ name }}" min="{{ lo }}" max="{{ hi }}" step="{{ step }}" value="{{ values.get(name, default) }}" required>
      </label>
      {% endfor %}
      {% for name, label, options in choices %}
      <label>{{ label }}
        <select name="{{ name }}">
          {% for code, text in options %}
          <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
          {% endfor %}
        </select>
      </label>
      {% endfor %}
      <button type="submit">Check risk</button>
    </form>
  </main>
</div>
</body>
</html>
"""


def read_inputs(form):
    row = {}
    for name, label, lo, hi, _, _ in NUMBERS:
        try:
            value = float(form[name])
        except (KeyError, ValueError):
            raise ValueError(f"Enter a number for {label}.")
        if not lo <= value <= hi:
            raise ValueError(f"{label} must be between {lo} and {hi}.")
        row[name] = value
    for name, label, options in CHOICES:
        allowed = {str(code): code for code, _ in options}
        if form.get(name) not in allowed:
            raise ValueError(f"Choose a value for {label}.")
        row[name] = allowed[form[name]]
    return pd.DataFrame([row])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def home():
    result = error = None
    if request.method == "POST":
        try:
            data = read_inputs(request.form)
            positive = model.predict(data)[0] == 1
            score = model.predict_proba(data)[0][list(model.classes_).index(1)]
            result = {
                "kind": "high" if positive else "low",
                "title": "Higher risk of heart disease" if positive else "Lower risk of heart disease",
                "score": round(float(score) * 100, 1),
            }
        except ValueError as exc:
            error = str(exc)
    return render_template_string(PAGE, numbers=NUMBERS, choices=CHOICES,
                                  values=request.form, result=result, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
