import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False
from argparse import ArgumentParser
parser = ArgumentParser()
parser.add_argument('workbook')
file_path = parser.parse_args().workbook
data = pd.read_excel(file_path)

X = data[[ '产业结构高级化', '人均地区生产总值(元)', '能源消费强度', '生活垃圾-无害化处理能力_吨/日']].values
y = data['Cluster'].values
clf = DecisionTreeClassifier(criterion='gini', max_depth=3, min_samples_leaf=2, random_state=66, min_samples_split=2)
clf.fit(X, y) 
plt.figure(figsize=(15,18))
plot_tree(
    clf, 
    feature_names=[ 'ISA', 'GDP', 'ECI', 'NHWTC'], 
    class_names=[str(i) for i in sorted(set(y))],  
    filled=True
)
plt.title("Decision Tree Visualization", fontsize=15)
plt.show()
predictions = clf.predict(X)
data['预测结果'] = predictions
output_path = '加权后的数据_预测结果4.xlsx'
data.to_excel(output_path, index=False)
leaf_ids = clf.apply(X)
unique_leaf_ids = np.unique(leaf_ids)
leaf_to_group = {leaf_id: group_id for group_id, leaf_id in enumerate(unique_leaf_ids, start=1)}
data['决策树分组'] = [leaf_to_group[leaf_id] for leaf_id in leaf_ids]
output_path = '加权后的数据_决策树分组结果4.xlsx'
data.to_excel(output_path, index=False)
