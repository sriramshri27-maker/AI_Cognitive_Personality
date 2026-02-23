# ml_train.py
import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# load DB using sqlite via pandas
DB_FILE = "personality.db"
assert os.path.exists(DB_FILE), "personality.db not found — run the app and submit some quizzes first."

# read table into DataFrame
import sqlite3
conn = sqlite3.connect(DB_FILE)
df = pd.read_sql_query("SELECT id, q1, q2, q3, q4, personality FROM user_response", conn)
conn.close()

if df.shape[0] < 6:
    print("Warning: very small dataset ({} rows). Model may be unreliable. Collect more samples.".format(df.shape[0]))

# features: q1..q4 (categorical answers)
X = pd.get_dummies(df[['q1','q2','q3','q4']].astype(str))
# label: personality
le = LabelEncoder()
y = le.fit_transform(df['personality'].astype(str))

print("Features shape:", X.shape, "Labels:", list(le.classes_))

# split for simple evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(set(y))>1 else None)

# train model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# evaluate
y_pred = clf.predict(X_test) if X_test.shape[0] > 0 else y_train
print("Accuracy (test):", accuracy_score(y_test, y_pred) if X_test.shape[0] > 0 else "N/A (no test split)")
if X_test.shape[0] > 0:
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# cross-val (if dataset large enough)
if df.shape[0] >= 10:
    scores = cross_val_score(clf, X, y, cv=5)
    print("Cross-val scores:", scores, "mean:", scores.mean())

# save model + label encoder + feature columns
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)
joblib.dump(clf, os.path.join(MODEL_DIR, "rf_personality.joblib"))
joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.joblib"))
joblib.dump(X.columns.tolist(), os.path.join(MODEL_DIR, "feature_columns.joblib"))

print("Model, label encoder and feature list saved to ./model/")