# DDF 测度、配对比较与附录 D1

模块将原表中的连续协同效率 `y` 记为 `SBM`，用投入产出数据独立计算 `DDF`。2008—2022 年的 274 个城市共有 4,110 条记录。两个指标各自用全部 4,110 个连续值确定一套 Jenks 五级自然断点，再按相同城市分组比较。筛选年份、删去城市、轮换训练样本时，每条记录的等级保持不变。

## 运行

在代码库根目录安装依赖后运行以下命令，保留 Python 的默认断言设置。

```bash
python efficiency/test_efficiency.py
python efficiency/reproduce.py --check-only
python efficiency/reproduce.py --workers 2
```

- 第一条用解析算例检验 DDF、SBM 与耦合计算，并核对研究样本的五级样本数和配对分组。
- 第二条复核源表、DDF 原问题与对偶解、Stata 面板、全期断点、逐条标签和 35 个折文件。程序从折外贡献还原分类得分、概率和 182 个特征权重，再检查 8,220 条配对预测与附录 D1。
- 第三条从投入产出表重新估计 DDF，再训练 35 个 XGBoost 模型，生成附录和图表。临时目录内的结果通过核验后移入 `efficiency/outputs/`。内存有限时可使用 `--workers 1`。

只需重建附录 D1 或重绘时，可分别运行 `python efficiency/rank_tables.py` 和 `python efficiency/figures.py`。图形数据来自 `outputs/results/importance.csv`，输出格式为 PDF、PNG 和 600 dpi TIFF。

## 输入与核验

| 文件 | 用途 |
|---|---|
| `inputs/production.xlsx` | 2006—2022 年，274 市共 4,658 行。Sheet1 提供 CO₂，Sheet2 提供 PM₂.₅。程序检查并移除 Sheet1 末尾的求和行 |
| `../data/source.xlsx` | 2008—2022 年基准连续得分和特征。按城市名称、年份与 DDF 明细匹配，按城市编码、年份排序 |
| `reference/ddf.csv`、`reference/continuous_comparison.csv` | 原始 DDF 逐行得分和连续指标比较，用于核验未改变的测度计算 |

**2022 年的原始记录有重复。** 按 K、E、L、GDP 和 CO₂ 五项数值核对，274 市仅有 107 种组合，其中 173 市的组合与同年其他城市相同，最大一组含 159 市。此核对不含 PM₂.₅。程序保留原值，`outputs/source_audit.csv` 记录源表行号和同年重复数。附录 D1 的 a 项剔除 2022 年后重估基准分类模型，DDF 的投入数据仍需回查。

## 效率测度

**DDF。** 每年使用全体 274 市，以规模报酬不变的产出方向距离函数衡量两项效率。三项投入为固定资本存量、能源消耗和从业人员数，期望产出为实际 GDP。减污模型的非期望产出为 PM₂.₅ 浓度，降碳模型为 CO₂ 年排放量。原表 Sheet2 仅标作 PM2.5，浓度定义沿用论文。

对被评价城市的正投入、期望产出和非期望产出 $(x,y,b)$，求解

$$
\max_{\lambda,\beta\ge0} \beta,\qquad
 X\lambda\le x,\quad Y\lambda\ge(1+\beta)y,\quad B\lambda=(1-\beta)b.
$$

参考集包含该城市。每行约束按被评价城市的相应指标缩放。令 PRE 和 CRE 分别等于对应的 $1-\beta$。在两项得分均属于 $[0,1]$ 且最大值为正时，令 $m=\min(\mathrm{PRE},\mathrm{CRE})$、$M=\max(\mathrm{PRE},\mathrm{CRE})$，计算

$$
 C=\sqrt{[1-(M-m)]\,m/M},\qquad T=(m+M)/2,\qquad \mathrm{SEPCR}=\sqrt{CT}.
$$

先按城市年度计算，再汇总。以新的对偶线性规划复核全部 9,316 个目标值。令逐行缩放后的投入矩阵为 $A$、GDP 行向量为 $g$、非期望产出行向量为 $q$，对偶最大化 $2v-\sum u_i$，满足 $-A^\top u+(g+q)^\top v\le q^\top$ 且 $u,v\ge0$。该目标为 $1-\beta$。已知参照集包含被评价城市，最优效率不超过 1。

## 五级分类与模型

`../sepcr_labels.py` 实现 Jenks 分级。断点值属于较低等级，低至高依次记为 1—5。表中断点为显示值。实际计算使用未舍入的双精度值，完整断点见 `outputs/results/specification.json`。按城市留出检验的是全期等级已定义条件下，对未参与拟合城市的分类表现。

| 指标 | 四个内部断点 | 第 1—5 级样本数 |
|---|---|---|
| SBM | 0.337950、0.424678、0.514853、0.653465 | 634、1,533、1,158、628、157 |
| DDF | 0.408358、0.581592、0.723699、0.870574 | 689、1,038、953、892、538 |

以城市编码为组，使用 GroupKFold 划分五折，打乱组别，种子为 42。同一城市的全部记录在每次拟合中只进入训练集或测试集之一。27 个候选特征中剔除 D1，保留 26 项。各折仅用训练数据拟合均值插补和极差缩放。XGBoost 训练 500 轮，树深 6，学习率 0.1，最小子节点权重 2，行、列抽样比例均为 0.8，种子为 42。

对每条折外记录，TreeSHAP 将五个类别各自的原始得分分解为偏置和特征贡献。去掉偏置后，先对同一记录多次测试中的绝对贡献取平均，再对记录和五个输出类别等权平均，最后在 26 个特征中归一化。重要性表示模型中的预测贡献，不直接说明因果关系。

## 配对结果和附录 D1

- `outputs/detail.csv` 为 2006—2022 年 DDF 明细，`outputs/SEPCR_DDF_2008_2022.dta` 为论文期面板。Stata 文件头的固定时间戳为 2000-01-01。约束误差、参照权重、对偶解分别见 `LP_diagnostics.csv`、`LP_peers.csv`、`dual_scores.csv`。
- `outputs/results/keys.csv` 记录原表行号、城市、年份、两种连续得分和等级。`folds.csv` 记录每次训练的断点与样本数。每次拟合的训练索引、测试索引、测试标签、贡献和概率见 `outputs/artifacts/`，索引对应 `keys.csv` 的 `index_0`。
- `outputs/results/continuous_comparison.csv` 中，两项连续得分的 Spearman 相关系数为 0.8495，按城市取期间均值后为 0.9244。
- `outputs/results/predictions_Jenks.csv` 含两项指标各 4,110 条折外预测。`overview.csv` 汇总各设定的样本、前五项特征及分类表现。两套指标的等级分布不同。

附录 D1 的比较基准固定为全期基准等级。a 至 e 依次表示去除 2022 年、去除四个直辖市、约 20% 城市训练、改用 DDF、限定 2011—2022 年。每项排名、秩相关和前五重合率从对应训练生成的特征贡献计算。
  
## 独立 SBM 诊断的边界

原表没有可追溯的逐城市 PRE、CRE、原始 Super-SBM 求解程序、前沿时间范围及将超效率得分转换到耦合定义域的规则。为检查这些选择的重要性，`sbm_diagnostic.py` 另用 DDF 投入表的 2008—2022 年记录，按年度独立估计一个明确设定的 CRS、非导向 SBM。常规步骤包含被评价城市，只有常规效率为 1 的观测才转入排除自身的超效率步骤。两阶段均通过 Charnes–Cooper 变换求解。具体超效率设定可参照 [Jiao 等，2022，第 2 节](https://doi.org/10.3389/fenvs.2022.950562)。

按被评价城市的正数值逐行缩放后，令 $X,G,B$ 分别表示三项投入、期望产出和非期望产出的相对量，$s_x,s_g,s_b$ 为对应的非负相对松弛量。以下两式均约束 $\lambda\ge0$，分母为正。常规 SBM 求解

$$
\min\frac{1-\mathrm{mean}(s_x)}{1+(s_g+s_b)/2},\quad
X\lambda+s_x=\mathbf{1},\quad G\lambda-s_g=1,\quad B\lambda+s_b=1.
$$

从三个矩阵中移除被评价城市的列后，超效率步骤求解

$$
\min\frac{1+\mathrm{mean}(s_x)}{1-(s_g+s_b)/2},\quad
X\lambda-s_x\le\mathbf{1},\quad G\lambda+s_g\ge1,\quad B\lambda-s_b\le1.
$$

诊断文件 `outputs/diagnostic/independent_sbm.csv` 单列常规得分、超效率得分和原表连续目标。用常规得分合成的指数与原表目标平均绝对差为 0.191626。超效率结果中有 182 个城市年度至少一项得分超过 1，在直接代入耦合公式时会超出定义域。程序没有截尾、归一化或用新值覆盖原表。上述诊断只反映指定前沿和投入表下的结果。恢复原始测度需要补齐原始程序、投入版本、前沿范围和进入耦合之前的转换规则。
