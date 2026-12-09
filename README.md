# 糖尿病住院患者 30 天再入院分析与预测

使用 UCI Diabetes 130-US Hospitals 历史住院数据，完成 PostgreSQL 分组统计和 Python 分类基线。重点展示数据清洗、患者级切分、模型比较及不平衡分类评估。

> **仅用于学习和方法演示。** 这不是临床验证模型，不能用于诊断、治疗、出院或患者管理决策。仓库不包含原始数据、患者级预测、患者标识或模型序列化文件。

## 项目问题与数据口径

- 数据源：[UCI Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)，DOI：[10.24432/C5230J](https://doi.org/10.24432/C5230J)。
- 数据规模：101,766 条住院记录、71,518 位患者。
- 预测目标：本次住院记录的 readmitted 等于 &lt;30；&gt;30 和 NO 记为非 30 天再入院，其他标签不纳入该二分类任务。
- SQL 描述统计：按既往住院次数分组，比较观测到的 30 天再入院率。该比例以**有效住院记录**为分母，不是去重患者数，并排除既往住院次数缺失的记录。

## 分析流程

1. 在 PostgreSQL 中创建原始表并导入 UCI CSV；用 SQL 统计记录与患者数，以及不同既往住院次数组的观测再入院率。
2. 使用 pandas 读取数据，把问号占位识别为缺失值并构造二分类标签。
3. 使用 patient_nbr 做分组切分，训练、验证与测试患者互不重叠（约 60/20/20）。
4. 在 sklearn Pipeline 中拟合缺失值填补、数值标准化和类别独热编码；比较逻辑回归、随机森林和 HistGradientBoosting。
5. 按验证集 Average Precision (AP) 选择模型，阈值仅依据验证集 F1 选择；最后在留出测试集上报告指标。

## 当前运行结果

| 测试集指标 | 结果 |
| --- | ---: |
| ROC-AUC | 0.6402 |
| Average Precision (AP) | 0.1955 |
| 测试集正例比例（AP 无技能基线） | 0.1104 |
| Recall（验证集 F1 阈值 0.1282） | 0.4314 |
| Precision（验证集 F1 阈值 0.1282） | 0.1840 |
| F1（验证集 F1 阈值 0.1282） | 0.2580 |

验证集 AP 选择了 HistGradientBoosting（AP 0.1899）。在分类不平衡时，Accuracy 单独不足以描述模型效果；这些指标反映的是这一次留出测试划分上的表现，不代表对未来医院、患者或人群的效果。

SQL 分组统计结果：

| 既往住院次数 | 住院记录数 | 30 天再入院记录数 | 观测再入院率 |
| --- | ---: | ---: | ---: |
| 0 | 67,630 | 5,706 | 8.44% |
| 1 | 19,521 | 2,523 | 12.92% |
| 2 次及以上 | 14,615 | 3,128 | 21.40% |

分组差异只是历史数据中的描述性关联，不说明既往住院次数导致再入院。

测试集预测概率分布（仅显示聚合直方图，不包含逐行记录）：

![测试集预测概率分布](reports/test_probability_distribution.png)

## 目录结构

~~~text
diabetes-readmission-analysis/
├── README.md
├── .gitignore
├── .gitattributes
├── requirements.txt
├── data/
│   └── README.md
├── sql/
│   ├── 01_create_diabetes_raw.sql
│   └── 02_analyze_diabetes_readmissions.sql
├── src/
│   └── train_readmission_baseline.py
└── reports/
    ├── README.md
    ├── metrics.json
    ├── validation_model_comparison.csv
    ├── classification_report.txt
    ├── readmission_rate_by_prior_stays.csv
    └── test_probability_distribution.png
~~~

运行脚本会在指定输出目录生成逐条测试预测和本地模型文件。它们**不会**放在仓库中；不要提交患者标识、单条预测或模型缓存。

## 环境与运行

要求 Python 3.11 或更高版本；依赖版本见 [requirements.txt](requirements.txt)。已整理的结果来自项目现有的一次运行，不需要重跑才能查看报告。

1. 从 UCI 数据集页面按其说明获取 diabetic_data.csv，放到 data/diabetic_data.csv。原始 CSV 被 .gitignore 排除，不要强行添加到 Git。
2. 在仓库根目录打开 PowerShell，安装依赖并运行：

~~~powershell
python -m pip install -r .
equirements.txt
python .\src	rain_readmission_baseline.py --data ".\data\diabetic_data.csv" --out ".\.local_runsaseline"
~~~

运行后的逐行预测、模型和临时结果写入 .local_runs/，此目录已忽略。若缺少 Python 依赖，请先确认使用 Python 3.11+。

## PostgreSQL 分组统计

本分析脚本对应 PostgreSQL。先创建名为 diabetes_readmission 的数据库，然后在 pgAdmin 连接该数据库：

1. 打开 sql/01_create_diabetes_raw.sql 并执行，创建 public.diabetes_raw 表。
2. 在 pgAdmin 中右键该表，选择 **Import/Export Data**，选择下载的 CSV 文件；格式选 CSV、Header 选 Yes、编码选 UTF-8。
3. 打开并执行 sql/02_analyze_diabetes_readmissions.sql 中的查询。每条 SELECT 可单独运行查看结果。

SQL 文件中没有本机数据库密码或机器路径。

## 结果文件说明

- reports/metrics.json：仅包含汇总的总体指标、切分信息和特征名称；本机数据路径已移除。
- reports/validation_model_comparison.csv：三个候选模型的验证集汇总指标。
- reports/classification_report.txt：留出测试集的汇总分类报告。
- reports/readmission_rate_by_prior_stays.csv：三组汇总统计，无患者级记录。
- reports/test_probability_distribution.png：测试集的汇总预测概率分布。

## 局限性

- 数据来自 1999–2008 年的美国医院，时间较早，不能直接代表当前医疗实践或其他国家地区。
- 项目使用随机患者分组，没有做按时间留出或外部医院验证；未完成校准、亚组公平性、临床效用或部署评估。
- 在当前测试集阈值下 Precision 为 0.1840，假阳性仍较多；阈值调整不代表临床阈值。
- 结果受到标签定义、历史数据质量、特征范围和一次数据切分影响，不能解释为因果关系或个体风险建议。

## 来源与许可

本仓库的代码、SQL 和文字由项目作者整理；**目前未附代码许可证**，如需复用请先联系作者。原始数据不随仓库分发，数据集来源、引用格式及许可请以 [UCI 数据集页面](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) 和 DOI 页面为准。

相关论文引用：

> Strack B, DeShazo JP, Gennings C, et al. Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. *BioMed Research International*. 2014;2014:781670. [doi:10.1155/2014/781670](https://doi.org/10.1155/2014/781670).
