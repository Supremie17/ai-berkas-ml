import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# 1. Load dataset
df = pd.read_csv("dataset_prioritas.csv")
print(df.head())
print(df.columns)

# 2. Feature & label
X = df[[
    "is_lengkap",
    "is_darurat",
    "lama_tunggu_hari",
    "skor"
]]

y = df["lewat_sla"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)

# 5. Evaluasi
y_pred = model.predict(X_test)
print("Akurasi:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# 6. Simpan model
joblib.dump(model, "model_prioritas.pkl")
print("Model disimpan sebagai model_prioritas.pkl")

sample = [[1, 0, 3, 40]]  # lengkap, normal, 3 hari, skor 40
print("Prediksi lewat SLA:", model.predict(sample))

