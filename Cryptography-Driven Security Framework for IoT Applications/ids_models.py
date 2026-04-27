import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("dataset/iot_security_dataset.csv")

X = df.drop("attack", axis=1)
y = df["attack"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

svm = SVC(kernel="rbf")
rf = RandomForestClassifier(n_estimators=100)

svm.fit(X_train, y_train)
rf.fit(X_train, y_train)

joblib.dump(svm, "models/svm_ids.pkl")
joblib.dump(rf, "models/rf_ids.pkl")

print("IDS Models Trained & Saved")
