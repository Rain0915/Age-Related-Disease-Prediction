# 年龄相关疾病分类模型比较

ICR · Logistic regression, gradient boosting and a neural network

在同一批 617 条 ICR 记录上，比较三种方法识别二分类标签 Class 的能力。项目用于学习表格分类和交叉验证，不能用于个体诊断或医疗决策。

![折外预测的 ROC 和混淆矩阵](results/comparison.png)

| 模型 | ROC AUC ↑ | 平衡准确率 ↑ | 对数损失 ↓ |
|---|---:|---:|---:|
| 逻辑回归 | 0.8790 | 0.8019 | 0.4279 |
| 梯度提升 | **0.9437** | **0.8159** | **0.2149** |
| 多层感知机 | 0.8538 | 0.7239 | 0.4519 |

[下载指标表](results/metrics.csv)。以上指标汇总五折的全部折外概率，每条记录只在未参与该折拟合时计分。分类阈值固定为 0.5。对数损失使用普通二元 log loss，与竞赛的加权计分口径有区别。

## 快速开始

建议使用 Python 3.10，在仓库根目录创建并激活独立虚拟环境。安装依赖后，以下检查无需原始数据或训练权重。

```
python -m pip install -r requirements.txt
python -m unittest -v
```

## 数据与复现

1. 从 [Kaggle ICR](https://www.kaggle.com/competitions/icr-identify-age-related-conditions/data) 按竞赛规则获取数据。
2. 将原版 train.csv 放入 data/。只需要这一份文件。请勿将竞赛原始数据提交至公开仓库。
3. 在仓库根目录运行下列命令，CPU 即可完成。

```
python benchmark.py
```

脚本输出 results/metrics.csv、comparison.png 与 importance.png。仓库只保留汇总指标，不保存逐条预测或可部署的患者分类器。

## 评估设计

- 使用同一套分层五折划分，随机种子为 42。排除 Id、目标列和额外的 greeks.csv，避免使用部署时缺失的辅助字段。
- EJ 的 A/B 映射为 0/1。各折单独在训练部分拟合中位数填补与 RobustScaler，再变换验证部分。
- 逻辑回归与梯度提升由 scikit-learn 训练。PyTorch MLP 使用 64 和 16 个隐藏单元、Dropout 与 AdamW，每折训练 30 轮。
- 结果来自单个小样本数据集，未做独立外部验证。树模型的特征重要性仅描述分裂贡献，不能解释因果关系。

![五折平均特征重要性](results/importance.png)
