
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


df = pd.read_csv("hand_landmarks.csv")


X = df.drop("etiket", axis=1)
y = df["etiket"]


X_egitim, X_test, y_egitim, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Eğitim veri sayısı:", len(X_egitim))
print("Test veri sayısı:", len(X_test))


rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_egitim, y_egitim)

rf_tahmin = rf_model.predict(X_test)

print("\n==== RANDOM FOREST ====")
print("Accuracy:", accuracy_score(y_test, rf_tahmin))
print(classification_report(y_test, rf_tahmin, zero_division=0))


svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    ))
])

svm_model.fit(X_egitim, y_egitim)

svm_tahmin = svm_model.predict(X_test)

print("\n=== SVM ===")
print("Accuracy:", accuracy_score(y_test, svm_tahmin))
print(classification_report(y_test, svm_tahmin, zero_division=0))

print("\n=== SVM KARIŞIKLIK MATRİSİ ===")
etiketler = sorted(y.unique())
print("Harf sırası:", etiketler)
print(confusion_matrix(y_test, svm_tahmin, labels=etiketler))


print("\n== MODEL KARŞILAŞTIRMASI ==")
print("Random Forest:", accuracy_score(y_test, rf_tahmin))
print("SVM:", accuracy_score(y_test, svm_tahmin))

joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(svm_model, "svm_model.pkl")

print("\nModeller başarıyla kaydedildi!")

