# DGP-Net：基于多维情感传播耦合的社交网络负面信息识别与干预系统

本仓库是一个本科科研项目的 GitHub 公开版。项目围绕社交网络负面信息传播问题，构建了一个“识别—干预”闭环系统，结合大语言模型九维情感标注、动态图神经网络和推荐式干预方法，实现对高风险负面传播节点的识别与正向内容推荐。

> 公开版不包含完整微博原始数据、处理后的图数据、模型权重、完整训练日志和 API 密钥，原因包括数据隐私、文件体积和公开展示合规性。

## 项目思路

传统文本分类方法容易忽略传播结构，单纯图模型又可能无法捕捉短文本中的情绪信号。本项目提出 DGP-Net 框架，将文本情绪、用户画像和传播拓扑共同纳入建模。

项目包括两层：

1. **识别层**：结合九维情感向量、用户画像和传播网络结构，输出节点级负面传播概率。
2. **干预层**：针对高风险节点，基于阈值判断、情感向量取反、协同过滤和 DQN 策略选择推荐正向内容。

## 数据结构

原始数据按照传播事件组织：

```text
data/raw/
├── events.txt
└── posts/
    ├── <event_id>.json
    └── ...
```

### `events.txt`

每一行表示一个事件级传播图：

```text
eid:<event_id>    label:<0_or_1>    <post_id_1> <post_id_2> ...
```

其中：

- `eid` 表示事件 ID；
- `label` 表示事件标签；
- 后面的 ID 列表表示该事件传播图中的微博节点。

### `posts/*.json`

每条微博节点包含文本内容、用户画像、互动指标、时间戳和父节点转发关系。常用字段包括：

```text
id, uid, text, original_text, parent, reposts_count, comments_count,
attitudes_count, followers_count, friends_count, verified, gender, t
```

其中 `parent` 字段用于构造传播边。

### `interim/llm_emotions.json`

该文件保存 LLM 生成的九维情感向量缓存：

```text
anxiety, depression, anger, fear, sadness, disgust, shame, envy, fatigue
```

原始运行结果中，该文件采用“微博节点 ID → 序列化 JSON 字符串”的形式保存。公开版仅保留脱敏样例，见 `sample_data/interim/`。

## 技术流程

```text
原始事件与微博 JSON 数据
        ↓
解析文本、用户画像和 parent 转发关系
        ↓
生成或读取 LLM 九维情感向量
        ↓
构造事件级传播图
        ↓
训练 DGP-Net 识别负面传播风险
        ↓
筛选高危节点
        ↓
推荐正向内容并选择干预动作
```

## 模型结构

DGP-Net 主要包含：

- **BiGCN**：建模传播链中的前向与反向关系；
- **GAT / GraphSAGE**：聚合邻居信息并识别关键节点；
- **MLP 分类器**：输出节点负面传播概率；
- **消融实验开关**：检验 BiGCN、GAT 和九维情感特征的边际贡献。

## 文件结构

```text
.
├── main.py                    # 一键运行入口
├── train.py                   # 模型训练脚本
├── evaluate.py                # 评估与干预流程
├── run_ablation.py            # 消融实验脚本
├── config/                    # 实验配置和环境变量模板
├── prompts/                   # LLM 情感标注 prompt
├── src/data_process/          # 数据解析、情感提取、图构建
├── src/models/                # DGP-Net 与基线模型
├── src/intervention/          # 阈值、向量取反、ItemCF、DQN
├── sample_data/               # 合成样例数据
├── results/                   # 轻量化结果摘要
├── docs/                      # 项目说明和数据字典
├── data/                      # 本地数据目录，Git 不追踪
└── checkpoints/               # 本地模型权重目录，Git 不追踪
```

## 报告中的核心结果

| 指标 | 数值 |
|---|---:|
| 传播图数量 | 150 |
| 原始微博数 | 126,706 |
| 有效样本数 | 126,447 |
| 报告 Accuracy | 0.9576 |
| 报告 AUC | 0.88 |
| 报告 AP | 0.9928 |
| 被干预高危节点平均负面传播概率 | 0.9999 |

对应摘要结果见 `results/metrics_summary.json`。

## 消融实验结果

原始 `results/ablation/` 文件夹包含五类模型结果：

```text
DGP-Net_Full
w_o_BiGCN
w_o_GAT
w_o_Emotion
Baseline_(GCN+SAGE)
```

公开版删除了每个版本下的 `.pt` 权重和完整训练日志，只保留 `results/ablation/ablation_summary.json` 与 `results/ablation/ablation_summary.csv`。

| 模型版本 | AUC | AP | Loss |
|---|---:|---:|---:|
| DGP-Net Full | 0.7074 | 0.9889 | 0.0133 |
| w/o BiGCN | 0.7775 | 0.9916 | 0.0133 |
| w/o GAT | 0.8637 | 0.9949 | 0.0134 |
| w/o Emotion | 0.7467 | 0.9906 | 0.0133 |
| Baseline (GCN+SAGE) | 0.7821 | 0.9916 | 0.0116 |

这些结果更适合解释为模型诊断，而不是简单的优劣排序。在当前数据划分下，部分简化模型的 AUC 高于完整模型，但所有模型在类别不平衡测试集中都保持较高 AP，说明项目更适合定位为高危节点筛查与科研展示系统，而非直接替代人工裁决的自动治理系统。

## 干预模块输出

公开版保留了一个小样本干预日志：

```text
results/samples/intervention_log_sample.csv
```

字段包括：

```text
graph_idx, node_idx, prob, recommended_items, scores, dqn_action
```

其中 `prob` 表示模型预测的负面传播概率，`recommended_items` 表示候选正向内容编号，`dqn_action` 表示 DQN 最终选择的干预动作。当前样例主要用于展示识别—干预流程，未来可进一步优化正向内容表示和相似度得分。

## 运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

完整运行：

```bash
python main.py
```

已有处理后图数据时跳过数据处理：

```bash
python main.py --skip-data
```

运行消融实验：

```bash
python main.py --ablation
```

仅评估已有模型：

```bash
python main.py --eval-only
```

## 数据与模型权重说明

公开版不包含真实微博数据、处理后的图数据、LLM 完整缓存和模型权重。`sample_data/` 中仅提供合成样例，用于展示输入文件格式。

本项目仅用于科研展示和作品集展示，不应在缺少人工复核、数据审计和平台规则适配的情况下直接作为自动化内容治理系统部署。
