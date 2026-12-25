# “PESTE”框架下中国城市减污降碳协同效率下的系统测度与驱动机制识别

本项目包含中国 274 个城市（2008—2022 年）减污降碳协同效率（SEPCR）的系统测度、驱动机制识别和相关复现分析。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| `original/` | 十个历史程序，包括决策树、随机森林、XGBoost、LightGBM、SVM、RFE、SHAP 与 CART |
| `efficiency/` | 协同效率测度与稳健性分析 |
| `panel/` | 城市分组、时间划分与面板模型评价 |
| `grouped/` | 城市分组交叉验证与全局重要性 |
| `holdout/` | 留出验证、SHAP 与 ALE 分析 |
| `temporal/` | 时期划分与贡献变化 |
| `cart/` | 城市类型划分及 CART 分析 |
| `validation/` | 分类模型验证 |
| `sensitivity/` | 敏感性与连续变量分析 |
| `curves/` | 贡献曲线比较 |
| `audit/`、`tests/` | 数据和结果核对及测试 |

## 安装与运行

建议使用 Python 3.12。安装依赖后从仓库根目录运行。

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python reproduce.py --integrity-only
```

Windows 使用 `.venv\Scripts\python.exe`，Linux/macOS 使用 `.venv/bin/python` 作为虚拟环境解释器。

主数据集为 `data/source.xlsx`（4,110 条城市年度记录）。附带的其他输入位于各模块的 `data/`、`inputs/` 目录。本仓库仅收录代码、数据和必要运行配置。历史核对基准、运行日志、已生成图件和输出均未收录。部分完整复现与核对命令还需要从原复现归档补充对应模块的 `reference/`、`reference7/` 或上游输出文件。

```bash
python reproduce.py --workers 3
python reproduce.py --check-only
python reproduce.py --only grouped holdout
```

`original/` 为历史程序的无注释副本；其输入格式与修订版入口不同，独立使用时应传入历史程序所需的工作簿并核对列位置，例如 `python original/DecisionTree.py path/to/C.xlsx`。历史工作簿与主数据的字段和标签布局不同，不能直接将主数据替换为历史程序输入。运行其 SHAP 示例另需 `pip install -r original/requirements.txt`。

当前代码保留原有估计方法与参数。历史程序仅做注释删除、两处误粘贴文件名修复、本地绝对路径参数化和 SHAP 标签数量对齐。原代码文件的指纹与整理后的指纹记于 `original/manifest.csv`。历史随机留出分析与分组、时间外验证应分别解释。具体复现需使用各模块要求的输入与参考文件。
