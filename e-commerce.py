# =========================
# IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import zipfile
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, roc_curve

# =========================
# LOAD DATASET
# =========================
zip_path = r"C:\Users\HP\Downloads\data.csv.zip"

with zipfile.ZipFile(zip_path, 'r') as z:
    file_name = z.namelist()[0]
    df = pd.read_csv(z.open(file_name), encoding='ISO-8859-1', nrows=50000)

print("\nDATASET LOADED:", df.shape)

# =========================
# FEATURE ENGINEERING
# =========================
df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
df['PurchaseCategory'] = (df['TotalAmount'] > df['TotalAmount'].median()).astype(int)

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['Month'] = df['InvoiceDate'].dt.month

# =========================
# CLEAN DATA
# =========================
df.dropna(subset=['CustomerID'], inplace=True)
df.fillna(df.median(numeric_only=True), inplace=True)

df = df.drop(['InvoiceNo', 'StockCode', 'Description', 'InvoiceDate'], axis=1)
df = pd.get_dummies(df, drop_first=True)

# =========================
# SPLIT DATA
# =========================
X = df.drop('PurchaseCategory', axis=1)
y = df['PurchaseCategory']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# SCALING
# =========================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# =========================================================
# 🔴 RANDOM FOREST
# =========================================================
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)

print("\n================ RANDOM FOREST =================")
print("Accuracy:", rf_acc)
print(classification_report(y_test, rf_pred))

# RF GRAPH 1 - Accuracy
plt.figure()
plt.bar(["Random Forest"], [rf_acc])
plt.title("Random Forest Accuracy")
plt.ylim(0, 1)
plt.show()

# RF GRAPH 2 - ROC
plt.figure()
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_prob)
plt.plot(fpr_rf, tpr_rf)
plt.title("Random Forest ROC Curve")
plt.show()

# RF FEATURE IMPORTANCE
plt.figure()
imp = rf.feature_importances_
idx = np.argsort(imp)[-10:]
plt.barh(range(len(idx)), imp[idx])
plt.yticks(range(len(idx)), X.columns[idx])
plt.title("Random Forest Feature Importance")
plt.show()

# =========================================================
# 🔵 LOGISTIC REGRESSION
# =========================================================
log = LogisticRegression(max_iter=1000)
log.fit(X_train_s, y_train)

log_pred = log.predict(X_test_s)
log_prob = log.predict_proba(X_test_s)[:, 1]

log_acc = accuracy_score(y_test, log_pred)
log_auc = roc_auc_score(y_test, log_prob)

print("\n================ LOGISTIC REGRESSION =================")
print("Accuracy:", log_acc)

# LR GRAPH 1 - Accuracy
plt.figure()
plt.bar(["Logistic Regression"], [log_acc])
plt.title("Logistic Regression Accuracy")
plt.ylim(0, 1)
plt.show()

# LR GRAPH 2 - ROC
plt.figure()
fpr_log, tpr_log, _ = roc_curve(y_test, log_prob)
plt.plot(fpr_log, tpr_log)
plt.title("Logistic Regression ROC Curve")
plt.show()

# =========================================================
# 🟢 SVM
# =========================================================
svm_base = LinearSVC()
svm = CalibratedClassifierCV(svm_base)
svm.fit(X_train_s, y_train)

svm_pred = svm.predict(X_test_s)
svm_prob = svm.predict_proba(X_test_s)[:, 1]

svm_acc = accuracy_score(y_test, svm_pred)
svm_auc = roc_auc_score(y_test, svm_prob)

print("\n================ SVM =================")
print("Accuracy:", svm_acc)

# SVM GRAPH 1 - Accuracy
plt.figure()
plt.bar(["SVM"], [svm_acc])
plt.title("SVM Accuracy")
plt.ylim(0, 1)
plt.show()

# SVM GRAPH 2 - ROC
plt.figure()
fpr_svm, tpr_svm, _ = roc_curve(y_test, svm_prob)
plt.plot(fpr_svm, tpr_svm)
plt.title("SVM ROC Curve")
plt.show()

# =========================================================
# 📊 FINAL COMPARISON GRAPH
# =========================================================
plt.figure(figsize=(7,5))

models = ["Random Forest", "Logistic Regression", "SVM"]
acc = [rf_acc, log_acc, svm_acc]
auc = [rf_auc, log_auc, svm_auc]

x = np.arange(len(models))

plt.bar(x - 0.2, acc, width=0.4, label="Accuracy")
plt.bar(x + 0.2, auc, width=0.4, label="ROC-AUC")

plt.xticks(x, models)
plt.ylim(0, 1)
plt.title("Final Model Comparison")
plt.legend()
plt.show()

# =========================================================
# FINAL RESULT
# =========================================================
print("\n================ FINAL RESULTS =================")
print("Random Forest:", rf_acc)
print("Logistic Regression:", log_acc)
print("SVM:", svm_acc)

best = max(
    {"RF": rf_acc, "LR": log_acc, "SVM": svm_acc},
    key=lambda x: {"RF": rf_acc, "LR": log_acc, "SVM": svm_acc}[x]
)

print("\n🔥 BEST MODEL:", best)
