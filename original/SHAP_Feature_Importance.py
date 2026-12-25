import pandas as pd
import shap
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
import numpy as np


from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('workbook')
data = pd.read_excel(parser.parse_args().workbook, engine='openpyxl')


y = data['y_encoded']
X = data.iloc[:, 2:32]

scaler = MinMaxScaler()
X_normalized = scaler.fit_transform(X)


model = LinearRegression()
model.fit(X_normalized, y)


explainer = shap.LinearExplainer(model, X_normalized)
shap_values = explainer.shap_values(X_normalized)


shap_importance = np.abs(shap_values).mean(axis=0)
shap_importance_normalized = shap_importance / shap_importance.sum()


feature_names = X.columns


shap_importance_output = {name: importance for name, importance in zip(feature_names, shap_importance_normalized)}


for name, importance in shap_importance_output.items():
    print(f"{name} importance: {importance:.4f}")
