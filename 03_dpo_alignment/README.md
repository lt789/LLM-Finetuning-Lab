# 03 · 用 DPO 提高科研摘要提取的忠实度

给定一段研究记录，模型要按任务、方法、准确率分三行回答。只取目标方案在测试集上的准确率，保留变化方向，缺失项写“未报告”。例如，召回率为 84.36%、准确率为 84.37% 时，第三行应为“准确率：84.37%”。

## 数据与划分

| 文件 | 偏好对 | 当前用途 |
|---|---:|---|
| [train.jsonl](data/train.jsonl) | 300 | 训练模型提高对 chosen 的相对偏好 |
| [validation.jsonl](data/validation.jsonl) | 60 | 比较轮次、学习率等配置，调参时用 `--split validation` |
| [test.jsonl](data/test.jsonl) | 100 | 训练前后评估，以及单独 eval |

每行包含 `prompt`、`chosen`、`rejected`、`category`、`pair_id`。10 类干扰覆盖任务、方法、数据划分、指标、数值和缺失信息等。每类分别有 30、6、10 对。同一 pair_id 的两条记录互换偏好答案，重新划分时请整组保留。调参应使用验证数据，避免根据测试分数选轮次。

## 运行

从仓库根目录执行。默认直接从指令模型开始，使用 LoRA Rank 8、Alpha 16、学习率 1e-5、3 轮，DPO 系数为 0.1。此入口不支持 `--four`。

```powershell
uv run --frozen python 03_dpo_alignment/run.py check
uv run --frozen python 03_dpo_alignment/run.py smoke
uv run --frozen python 03_dpo_alignment/run.py train
uv run --frozen python 03_dpo_alignment/run.py list
```

默认 train 和 eval 都对照验证集和测试集。若计划试多组参数，请在训练命令后加 `--split validation`，根据验证集选定配置后再用 `eval --split test --run 实验名`。验证集不参与梯度更新，程序不会自动挑选最佳轮次。

若想从同一底模的 SFT 适配器开始，请先训练对应的 SFT 模型，再按实际目录名调整示例。脚本先将 SFT 权重合并到底模，再训练独立的 DPO 适配器。请保留原 SFT 目录，移动后可在推理时用 `--sft` 指定新路径。

```powershell
uv run --frozen python 03_dpo_alignment/run.py train --sft 01_identity_assistant/outputs/lora_r8_epoch10_lr1e-4/adapter
```

## 正式训练成功后的文件

首次默认训练成功后会写入 14 个文件。实际模型和输出由本地运行生成。重复训练追加 `_2`、`_3`，每次仅保存最后一轮的适配器。

```text
outputs/dpo_r8_epoch3_lr1e-5/
├── adapter/
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── README.md
│   └── training.json
├── validation/
│   ├── before.json
│   ├── after.json
│   ├── answers.csv
│   ├── scores.json
│   └── category_scores.csv
└── eval/
    ├── before.json
    ├── after.json
    ├── answers.csv
    ├── scores.json
    └── category_scores.csv
```

`adapter/` 保存配置、增量权重、模型卡和训练记录。`training.json` 记录底模、SFT 路径、训练目标、LoRA 参数、轮数、DPO 系数、评估范围、逐步损失、用时和峰值显存。加载时需要保留底模与相关 SFT 权重。

`validation/` 对应 60 对验证数据，`eval/` 对应 100 对测试数据。只指定一个集合时仅生成该集合的目录。两个目录的文件含义相同。

| 文件 | 内容 |
|---|---|
| `before.json` | 训练起点的预测和评分。若使用 SFT，起点包含 SFT 权重 |
| `after.json` | 应用 DPO 适配器后的同题预测和评分 |
| `answers.csv` | 问题、偏好对、两次回答、组号及逐题指标，可用 Excel 查看 |
| `scores.json` | 整个集合的 before 和 after 三项平均分 |
| `category_scores.csv` | 各类样本数及三项指标前后均值，每类一行 |

[评分与导出](evaluate.py) · [训练与权重加载](../common/lab.py) · [跨实验汇总](compare.py)

## 复测与读分

`eval` 暂停 DPO 适配器生成基线回答，再启用它生成新回答。已存在的报告会保留，新报告写到 `validation_2/`、`eval_2/` 等目录。用 `list` 确认目录名。`ask` 仅打印回答，`check`、`smoke` 和 `list` 不保存实验文件。

```powershell
uv run --frozen python 03_dpo_alignment/run.py eval --run dpo_r8_epoch3_lr1e-5 --split test
uv run --frozen python 03_dpo_alignment/run.py ask --run dpo_r8_epoch3_lr1e-5 --prompt "按任务、方法、准确率分三行提取摘要内容，缺失写未报告。摘要：本文使用迁移学习改进文本分类。"
uv run --frozen python 03_dpo_alignment/compare.py
```

最后一条命令读取所有已保存的训练记录和各次评分，更新 `outputs/comparison.csv` 和 `outputs/comparison.md`。验证与测试分行展示，不混合计分。

| 指标 | 判定 | 如何解读 |
|---|---|---|
| `preferred` | chosen 的回答总对数概率高于 rejected | 反映给定二选一时的相对偏好 |
| `exact` | 自由生成的整段文字与 chosen 一致 | 对格式和内容都敏感 |
| `accuracy_line` | 输出中含与目标最后一行完全一致的行 | 不检查任务、方法，也可能漏掉额外矛盾内容 |

先对照同一问题的两次 `prediction`，再按 `category` 查看失败案例。若偏好命中率上升而整段匹配率未提升，重点检查自由生成时的字段和格式。
