import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import LabelBinarizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimSun']
rcParams['font.size'] = 12
rcParams['axes.unicode_minus'] = False


from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('workbook')
data = pd.read_excel(parser.parse_args().workbook, engine='openpyxl')


y = data['y']
X = data.iloc[:, 2:28]


if y.isnull().any():
    print("Warning: 'y' contains NaN values. Filling them with the mode of 'y'.")
    y = y.fillna(y.mode()[0])


y = y - 1


imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)


scaler = MinMaxScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = DecisionTreeClassifier(
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)


model.fit(X_train, y_train)


feature_importances = model.feature_importances_
feature_importance_df = pd.DataFrame({
    'Feature': data.columns[2:28],
    'Importance': feature_importances
}).sort_values(by='Importance', ascending=False)


feature_importance_df['Rank'] = range(1, len(feature_importance_df) + 1)
print("\nFeature Importances and Rankings:")
print(feature_importance_df)


feature_importance_df.to_excel("Feature_Importance_Ranking.xlsx", index=False)


plt.figure(figsize=(10, 6))
plt.barh(feature_importance_df['Feature'], feature_importance_df['Importance'], color='skyblue')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('Feature Importance')
plt.gca().invert_yaxis()
plt.show()


lb = LabelBinarizer()
y_test_bin = lb.fit_transform(y_test)
y_pred_proba_bin = model.predict_proba(X_test)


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
plt.title("决策树模型的ROC曲线")
plt.legend(loc="lower right")
plt.show()
