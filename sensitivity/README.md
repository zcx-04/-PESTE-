# 敏感性检验

在项目根目录运行以下命令。第一条读取已有结果并核对，第二条重训全部模型后自动核对。

~~~bash
python sensitivity/reproduce.py --check-only
python sensitivity/reproduce.py --workers 3
~~~

## 分类与回归

分类目标由项目根目录的 `sepcr_labels.py` 从连续效率值 y 生成。对 274 个城市在 2008—2022 年的 4,110 条记录统一计算 Jenks 五级自然断点，断点值归入较低一级。各等级分别有 634、1,533、1,158、628、157 条记录。五折验证、删除解释变量及变更随机种子时均沿用这套标签。XGBoost 内部使用 0 到 4 编码，结果按 1 到 5 级报告。

分类基准保留除 D1 外的 26 个指标。按城市分成五折，同一城市所有年份进入同一折，每折仅用训练城市拟合归一化参数。XGBoost 使用 500 轮迭代。基准分折和模型随机种子均为 42。

- 固定两个种子，运行完整模型和 8 组删变量模型，计算折外预测、TreeSHAP 与累积局部效应（ALE）。
- 在完整模型和删除 B3、C5 的模型中，依次把分折种子或模型种子改成 43 至 46，另一个种子保持 42，共增加 16 组。每组保存折外预测及 A1、B4、E3、E5 的 ALE。
- 全部 25 组共训练 125 次。解释曲线沿各解释变量的十分位点计算，横坐标只用于比较该变量不同取值下的效应。SEPCR 等级始终使用 Jenks 自然断点。

连续回归直接以 y 为因变量，使用同一组 26 个指标和种子 42 的城市五折验证。直方图梯度提升回归模型给出折外预测。每折对单个变量或成对变量置换 20 次，整段交换城市时间序列，保持年份对应。置换前后均方误差的变化用于衡量变量重要性。

## 结果与复核

| 文件或目录 | 内容 |
| --- | --- |
| `outputs/seeds/performance.csv` | 25 组折外准确率、宏平均 AUC（OvR）、第 5 级 AUC 和对数损失 |
| `outputs/seeds/oof.npz` | 各组城市及年份、Jenks 等级、折号和五级预测概率，组序与 performance.csv 一致，概率列依次为第 1 至 5 级 |
| `outputs/seeds/importance.csv` | 9 组固定种子模型的各特征平均绝对 SHAP 值及排名，share 为 0 到 1 的比例 |
| `outputs/seeds/profiles.csv` | ALE_pp 以概率百分点计，ALE_margin 以模型原始分值计 |
| `outputs/seeds/SHAP_ALE.csv` | 同一解释变量区间内的平均 SHAP 值和两端 ALE 均值，均使用原始分值 |
| `outputs/seeds/*_comparison.csv` | 分别比较解释方法、删变量前后的曲线、重要性排名和种子变化 |
| `outputs/continuous/class_check.csv` | 五级的实际样本最小值、最大值和数量 |
| `outputs/continuous/oof.csv` 与 `scores.csv` | 连续值折外预测、各折及合并评价指标 |
| `outputs/continuous/permutation_repeats.csv` 与 `importance.csv` | 逐次置换记录及加权汇总 |

核对程序由原始工作簿重新生成标签和城市折号，从逐行预测重算分类与回归指标。分类基准的指标、SHAP 重要性及重合的 ALE 曲线与 `grouped/reference/ale` 下的独立结果核对。连续回归与本目录 reference 下的得分和重要性表核对。排名表中被删除变量对应位置留空，成对置换没有单变量排名。
