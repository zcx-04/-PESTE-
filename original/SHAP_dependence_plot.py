import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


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

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)


explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)


feature_names = [f"$x_{{{i}}}$" for i in range(1, X.shape[1] + 1)]


colors = ["#007daf", "#E5404B"]
custom_cmap = LinearSegmentedColormap.from_list("custom_blue", colors)


shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="dot", cmap=custom_cmap)
