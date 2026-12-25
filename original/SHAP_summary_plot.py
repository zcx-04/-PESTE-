import shap
import xgboost as xgb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('workbook')
data = pd.read_excel(parser.parse_args().workbook, engine='openpyxl')


y = data['y']
X = data.iloc[:, 2:28]


if y.isnull().any():
    print("目标变量 'y' 中存在缺失值，正在处理...")
    y = y.dropna()
    X = X.iloc[y.index]


y = y - 1


imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)


scaler = MinMaxScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)


model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.1,
    min_child_weight=2,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)


model.fit(X_train, y_train)


explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)


mean_shap_values = np.mean(shap_values, axis=2)


feature_names = list(data.columns[2:28])


print(f"Shape of SHAP values: {shap_values.shape}")
print(f"Shape of X_test: {X_test.shape}")


assert mean_shap_values.shape[1] == X_test.shape[1], "SHAP values and X_test feature sizes do not match."


print(f"Number of features in feature_names: {len(feature_names)}")


if not isinstance(feature_names, list):
    feature_names = list(feature_names)


plt.figure(figsize=(35, 10))


shap.summary_plot(mean_shap_values, X_test, feature_names=feature_names, plot_type="dot", max_display=26)


plt.subplots_adjust(bottom=0.2)


plt.show()
