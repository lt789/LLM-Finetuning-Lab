# 大模型微调实验室

从手写低秩矩阵开始，在 Qwen2.5-0.5B-Instruct 上练习身份微调、四位量化和偏好优化。所有命令都在 `LLM-Finetuning-Lab` 根目录的 PowerShell 中执行。

| 实验 | 要回答的问题 | 查看结果 |
|---|---|---|
| [00 · 手写 LoRA](00_lora_basics/README.md) | Rank 多大才能拟合已知的秩 4 增量？ | [参数量与测试误差](00_lora_basics/rank_results.csv) |
| [01 · 星舟身份微调](01_identity_assistant/README.md) | 学会自我介绍后还能回答无关问题吗？ | `eval/answers.csv` |
| [02 · LoRA 与 QLoRA](02_lora_vs_qlora/README.md) | 四位量化怎样影响显存、用时和回答？ | `outputs/comparison.md` |
| [03 · DPO 偏好优化](03_dpo_alignment/README.md) | 模型能否区分摘要事实和干扰信息？ | `validation/` 与 `eval/` 的逐题、分类和整体评分 |

## 第一次运行

项目使用 Python 3.11 或更高版本和 uv。依赖与下载源见 [pyproject.toml](pyproject.toml)，版本由 [uv.lock](uv.lock) 固定。首次准备环境可能需要联网。

```powershell
uv sync --frozen
uv run --frozen python 00_lora_basics/04_train_lora.py
uv run --frozen python common/check_all.py check
uv run --frozen python common/check_all.py smoke
```

`check` 检查 01 至 03 的训练与测试输入。`smoke` 使用随机微型模型、两条训练样本和每个评估集合各一道题完成一次更新，不下载底模或保存实验结果。正式训练首次可能下载权重，也可为 `train` 加 `--model` 和本地模型目录。普通 LoRA 可用 `--cpu`，四位训练依赖 CUDA 和 bitsandbytes。

## 训练与选择权重

```powershell
uv run --frozen python 01_identity_assistant/run.py train
uv run --frozen python 01_identity_assistant/run.py list
uv run --frozen python 01_identity_assistant/run.py ask --run lora_r8_epoch3_lr1e-4 --prompt "你是谁？"
```

最后一条使用默认首次训练的结果。查看新模型时，按 `list` 返回的目录名替换 `--run`。也可传完整路径、适配器路径，或用 `--rank`、`--epochs`、`--lr` 筛选。默认匹配 LoRA Rank 8，多组匹配时选择训练记录修改时间最新的一组。

[共享流程](common/lab.py) 默认训练 3 轮，Rank 8、Alpha 16，适配 q_proj 和 v_proj。每次累计最多 4 条样本的梯度，问题与目标回答合计上限 256 tokens。01、02 默认学习率 1e-4，03 为 1e-5。每次只保存最后一轮，重名目录追加 `_2`、`_3`。

## 到哪里找结果

- 01、02 在各自 `outputs/<实验名>/adapter/` 保存权重、配置、模型说明和 `training.json`。`eval/` 保存两份预测 JSON、`answers.csv` 和 `scores.json`。再次评估另建 `eval_2/` 等目录。
- 01、02 各用 24 条身份训练数据。3 道身份测试和 [24 道通用测试](common/generalization.jsonl) 分开计分。短答未匹配可能是格式差异，请核对逐题回答。
- 03 在 `adapter/` 保存权重和训练记录，在 `validation/`、`eval/` 分别保存验证集和测试集的预测、逐题对照、整体和分类评分。调参可用 `--split validation`，选定配置后再评估测试集。

## 项目 03 · 六组 DPO 实验与提示词对照

[实验结果与指标解释](03_dpo_alignment/README.md)记录了 1 至 6 轮 DPO 的验证与测试结果，以及底模和六组适配器在三套提示下的表现。给定两个答案时的偏好、实际生成的内容和输出格式分别计分。第 5 轮在同一批 60 道验证题上，用原始提示时没有一题同时满足内容与格式要求，换成 V2 分行模板后有 43 题同时满足。

先准备本地 DPO 权重。已有实验可直接运行下列命令。第一条仅从已有记录重建 CSV、Markdown、离线 HTML 和 Excel 汇总。第二条会加载模型并对验证集做提示词对照，不更新权重。

```powershell
uv run --frozen python 03_dpo_alignment/compare.py
uv run --frozen python 03_dpo_alignment/prompt_experiment.py --split validation
```

训练汇总位于 `03_dpo_alignment/outputs/comparison.html`，提示词报告位于 `03_dpo_alignment/outputs/prompt_experiment/<本次目录>/comparison.html`。两份报告比较的条件不同。提示词验证分数不能替代测试集表现。

## GitHub 仓库内容

仓库包含代码、示例数据、依赖锁文件及文档中的实验记录。[忽略规则](.gitignore) 排除虚拟环境、权重、缓存和各项目的 `outputs/`。克隆后请先运行对应项目的 `train`，再使用 `list` 确认本地权重目录。文档中的实验分数来自已有本地记录。
