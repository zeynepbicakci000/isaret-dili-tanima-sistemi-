
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


df = pd.read_csv("veriset2_hand_landmarks.csv")

X = df.drop("etiket", axis=1)
y = df["etiket"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Eğitim örnekleri:", len(X_train))
print("Test örnekleri:", len(X_test))
print("Sınıf sayısı:", y.nunique())


rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)
rf_prediction = rf_model.predict(X_test)

print("\n===== RANDOM FOREST =====")
print("Accuracy:", accuracy_score(y_test, rf_prediction))
print(classification_report(y_test, rf_prediction))

joblib.dump(rf_model, "veriset2_random_forest_model.pkl")
print("\nRandom Forest Karışıklık Matrisi:")

etiketler = sorted(y.unique())

rf_cm = confusion_matrix(
    y_test,
    rf_prediction,
    labels=etiketler
)

print(pd.DataFrame(
    rf_cm,
    index=etiketler,
    columns=etiketler
))


svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        kernel="rbf",
        C=10,
        gamma="scale",
        class_weight="balanced"
    ))
])

svm_model.fit(X_train, y_train)
svm_prediction = svm_model.predict(X_test)

print("\n===== SVM =====")
print("Accuracy:", accuracy_score(y_test, svm_prediction))
print(classification_report(y_test, svm_prediction))

joblib.dump(svm_model, "veriset2_svm_model.pkl")
print("\nSVM Karışıklık Matrisi:")

svm_cm = confusion_matrix(
    y_test,
    svm_prediction,
    labels=etiketler
)

print(pd.DataFrame(
    svm_cm,
    index=etiketler,
    columns=etiketler
))

print("\nModeller kaydedildi!")
