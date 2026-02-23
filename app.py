from flask import Flask, render_template, request
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import os, joblib
import pandas as pd

app = Flask(__name__)

# --- Database setup ---
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
db_path = os.path.join(BASE_DIR, "personality.db")
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + db_path
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- Database Model ---
class UserResponse(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    q1 = db.Column(db.String(50))
    q2 = db.Column(db.String(50))
    q3 = db.Column(db.String(50))
    q4 = db.Column(db.String(50))
    personality = db.Column(db.String(50))
    date = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# --- Load AI model if it exists ---
MODEL_DIR = os.path.join(BASE_DIR, "model")
ml_model = None
label_encoder = None
feature_columns = None

if os.path.exists(MODEL_DIR):
    try:
        ml_model = joblib.load(os.path.join(MODEL_DIR, "rf_personality.joblib"))
        label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
        feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))
        print("✅ AI Model Loaded Successfully.")
    except Exception as e:
        print("⚠️ Could not load AI Model:", e)
else:
    print("⚠️ No model directory found yet. Please run ml_train.py first.")

# --- Routes ---
@app.route('/')
def home():
    return render_template('quiz.html')

@app.route('/result', methods=['POST'])
def result():
    q1 = request.form['q1']
    q2 = request.form['q2']
    q3 = request.form['q3']
    q4 = request.form['q4']

    # If AI model is available
    if ml_model is not None and feature_columns is not None:
        # Convert user answers to dataframe
        row = pd.DataFrame([{'q1': q1, 'q2': q2, 'q3': q3, 'q4': q4}])
        X = pd.get_dummies(row[['q1','q2','q3','q4']].astype(str))

        # Ensure all training columns exist
        for c in feature_columns:
            if c not in X.columns:
                X[c] = 0
        X = X[feature_columns]

        pred_idx = ml_model.predict(X)[0]
        personality = label_encoder.inverse_transform([pred_idx])[0]
        desc_map = {
            "Analytical Thinker": "You are logical, structured, and great at solving problems step by step.",
            "Empathic Thinker": "You are guided by emotions, empathy, and understanding people deeply.",
            "Creative Visualizer": "You are imaginative, spontaneous, and love thinking in pictures or patterns."
        }
        desc = desc_map.get(personality, "You are a unique thinker!")
    else:
        # Fallback (if model not ready)
        logic = emotion = creative = 0
        if q1 == 'logic': logic += 2
        if q1 == 'emotion': emotion += 2
        if q1 == 'visual': creative += 2
        if q2 == 'step': logic += 2
        if q2 == 'creative': creative += 2
        if q2 == 'fast': logic += 1
        if q3 == 'reading': logic += 1
        if q3 == 'listening': emotion += 1
        if q3 == 'doing': creative += 2
        if q4 == 'calm': logic += 2
        if q4 == 'emotional': emotion += 2
        if q4 == 'avoid': creative += 1

        if logic > emotion and logic > creative:
            personality = "Analytical Thinker"
            desc = "You are logical, structured, and great at solving problems step by step."
        elif emotion > logic and emotion > creative:
            personality = "Empathic Thinker"
            desc = "You are guided by emotions, empathy, and understanding people deeply."
        else:
            personality = "Creative Visualizer"
            desc = "You are imaginative, spontaneous, and love thinking in pictures or patterns."

    # Save to database
    entry = UserResponse(q1=q1, q2=q2, q3=q3, q4=q4, personality=personality)
    db.session.add(entry)
    db.session.commit()

    return render_template('result.html', personality=personality, desc=desc)
@app.route('/dashboard')
def dashboard():
    results = UserResponse.query.all()

    # Count personalities
    labels = ['Analytical Thinker', 'Creative Visualizer', 'Empathic Thinker']
    counts = [0, 0, 0]

    for r in results:
        if r.personality == 'Analytical Thinker':
            counts[0] += 1
        elif r.personality == 'Creative Visualizer':
            counts[1] += 1
        elif r.personality == 'Empathic Thinker':
            counts[2] += 1

    return render_template('dashboard.html', results=results, labels=labels, values=counts)
if __name__ == '__main__':
    app.run(debug=True)