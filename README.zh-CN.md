# MuSeR · 长序列多兴趣召回

[English](README.md) · [论文原文](https://arxiv.org/abs/2609.23677) · [公式与张量](docs/method.md) · [数据格式](docs/data.md) · [验证记录](docs/validation.md)

这个 PyTorch 项目根据 Yongkang Fu 等人的 [MuSeR: Scalable Long-sequence Recommendation with Multi-interest Modeling](https://arxiv.org/abs/2609.23677) 构建。模型将用户历史压缩成多个兴趣向量，每个候选物品根据自身特征对这些兴趣分配权重，再计算召回分数。

## 项目内有什么

- **分层时序压缩**。近期行为逐条保留，中期和早期行为按不同窗口求和，尾部不足一个窗口的事件也会保留。
- **多兴趣建模**。Transformer 编码压缩后的历史，多个可训练查询提取兴趣。候选物品通过余弦相似度选择兴趣组合。
- **训练目标**。使用未来多个物品作为正样本，分别与负样本计算对比损失，同时约束不同兴趣的内积。可传入预计算内容向量，也可只用物品 ID。
- **召回与分析**。支持全库分块精确检索、小规模分层图搜索、长短期兴趣融合，输出候选得分和各兴趣的权重。
- **数据和评估**。提供人工数据、Amazon Reviews 2023 转换、按时间划分数据、训练集词表、检查点和 Recall、NDCG、MRR、命中率、覆盖率。

## 快速运行

使用 Python 3.11 或更新版本。以下命令在 CPU 上生成数据、训练、加载模型并输出预测。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
muser demo --output outputs/demo
```

打开 `outputs/demo/predictions.jsonl` 能看到两条请求，一条有 72 次历史行为，另一条为空历史。`metrics.json` 记录训练和评估信息，`model.pt` 保存模型配置、物品词表、时间边界和权重。

例如，把下一行保存到 `outputs/query.jsonl`，物品从最早到最近排列。

```json
{"query":"visit-1","history":["sku-012","sku-014","sku-031","sku-032"]}
```

```bash
muser predict --checkpoint outputs/demo/model.pt --queries outputs/query.jsonl --k 5 --output outputs/top5.jsonl
```

每个请求返回 `query`、有效历史长度 `history_length` 和按得分降序排列的 `recommendations`。每个候选包含物品 ID、混合兴趣向量与物品之间的余弦相似度 `score` 以及兴趣权重 `interest_weights`。同一个用户面对不同候选时，权重可能不同。得分范围为 −1 到 1，不能直接当作点击概率。

## 压缩示例

把按时间发生的 11 次行为编号为 1 到 11。设最近 2 条逐条保留，中期截止到倒数第 6 条，中期和早期的池化步长分别为 2 和 4。编码器按从近到远的顺序收到 6 个向量。

```text
近期            中期                 早期
[11] [10]       [9,8] [7,6]          [5,4,3,2] [1]
```

每一组内对物品向量求和。执行 `python examples/inspect_history.py` 可查看一次前向计算中的注意力、兴趣权重以及长短期融合结果。

## 分阶段运行

```bash
muser generate --output outputs/data
muser train --events outputs/data/events.jsonl --features outputs/data/features.jsonl --epochs 2 --output outputs/model.pt
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --split validation --k 10
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --split test --k 10
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --mode beam --beam 16 --k 10
```

训练数据每行包含字符串 `user`、字符串 `item` 和非负整数 `time`。程序按全局不同时间戳划分约 70%、10%、20% 的训练、验证和测试窗口。相同时间戳的行为不会跨越切分边界。物品词表只从训练窗口构建，评估期新增的目标物品计为未命中。省略 `--features` 可运行纯 ID 模型。

## 代码与复现范围

先从 [data.py](src/muser/data.py) 看历史和目标如何划分，再看 [model.py](src/muser/model.py) 的压缩与多兴趣提取、[objective.py](src/muser/objective.py) 的损失和 [retrieval.py](src/muser/retrieval.py) 的检索。[pipeline.py](src/muser/pipeline.py) 串联训练、预测和评估。

默认用 32 维隐层和 4 个兴趣查询。`examples/paper.json` 收录论文报告的主干参数与公开数据长度上限 50。`examples/long.json` 用紧凑网络接收最长 10 万条历史。请求里的内容向量由外部提供，人工样例使用类别指示向量。项目采用显式余弦打分与本地图搜索，未运行文本蒸馏、工业多目标排序或分布式缓存服务。

[数据文档](docs/data.md) 提供公开数据转化与时间切分说明。[实验文档](docs/experiments.md) 说明如何控制压缩、查询数量、特征和搜索方式。验证使用人工数据，指标只反映该次运行。代码采用 [MIT](LICENSE) 许可。
