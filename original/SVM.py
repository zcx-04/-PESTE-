import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, roc_auc_score
from sklearn.preprocessing import MinMaxScaler, LabelBinarizer
from sklearn.impute import SimpleImputer
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimSun']
rcParams['font.size'] = 12

from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('workbook')
data = pd.read_excel(parser.parse_args().workbook, engine='openpyxl')


print("Column names:", data.columns)


y = data['y']
X = data.iloc[:, 2:28]


if y.isnull().any():
    print("Target variable 'y' contains missing values. Handling missing values...")
    y = y.dropna()
    X = X.iloc[y.index]


y = y - 1


imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)


scaler = MinMaxScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = SVC(
    kernel='rbf',
    C=1.0,
    gamma='scale',
    probability=True,
    random_state=42
)


model.fit(X_train, y_train)


y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=1)
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')


print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1 Score: {f1}")


cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)


results = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print("\nActual vs Predicted values:")
print(results)


print("\nCalculating feature importance using permutation importance...")
perm_importance = permutation_importance(model, X_test, y_test, scoring='accuracy', n_repeats=10, random_state=42)


perm_importance_mean = perm_importance.importances_mean
normalized_importance = perm_importance_mean - perm_importance_mean.min()


feature_importance_df = pd.DataFrame({
    'Feature': data.columns[2:28],
    'Importance': normalized_importance
}).sort_values(by='Importance', ascending=False)
feature_importance_df['Rank'] = range(1, len(feature_importance_df) + 1)


print("\nFeature Importances and Rankings (via Permutation Importance):")
print(feature_importance_df)


feature_importance_df.to_excel("SVM_Feature_Importance_Ranking.xlsx", index=False)


plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('Feature Importance (Normalized Permutation Importance)')
plt.gca().invert_yaxis()
plt.show()


lb = LabelBinarizer()
y_test_bin = lb.fit_transform(y_test)
y_pred_proba_bin = y_pred_proba

lb.classes_ = np.array([1, 2, 3, 4, 5])

auc_scores = {}
n_classes = y_test_bin.shape[1]
for i in range(n_classes):
    roc_auc = roc_auc_score(y_test_bin[:, i], y_pred_proba_bin[:, i])
    auc_scores[lb.classes_[i]] = roc_auc
    print(f"AUC for Class {lb.classes_[i]}: {roc_auc:.2f}")


macro_auc = np.mean(list(auc_scores.values()))
print(f"\nMacro AUC: {macro_auc:.2f}")


plt.figure(figsize=(8, 6))
for i in range(n_classes):
    fpr, tpr, thresholds = roc_curve(y_test_bin[:, i], y_pred_proba_bin[:, i])
    roc_auc = auc_scores[lb.classes_[i]]
    plt.plot(fpr, tpr, label=f"类别{lb.classes_[i]}(AUC={roc_auc:.2f})")


plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel("假阳性率")
plt.ylabel("召回率")
plt.title("SVM模型的ROC曲线")
plt.legend(loc="lower right")
plt.show()
