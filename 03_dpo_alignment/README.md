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

首次默认训练成功后会写入 14 个原始文件，另在 reports 下生成三份报告。实际模型和输出由本地运行生成。重复训练追加 `_2`、`_3`，每次仅保存最后一轮的适配器。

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
├── eval/
│   ├── before.json
│   ├── after.json
│   ├── answers.csv
│   ├── scores.json
│   └── category_scores.csv
└── reports/
    ├── report.md
    ├── report.html
    └── report.xlsx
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

`eval` 暂停 DPO 适配器生成基线回答，再启用它生成新回答。原始预测和评分按次保留，新增结果写到 `validation_2/`、`eval_2/` 等目录。`reports/` 中的三份汇总会覆盖更新。用 `list` 确认目录名。`ask` 仅打印回答，`check`、`smoke` 和 `list` 不保存实验文件。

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


## 查看评估报告

正式训练或加载权重复测完成后，程序会读取各次验证和测试的原始预测，为当前实验生成以下文件。终端显示阶段进度、每轮训练步数、当前损失、累计平均损失和 GPU 显存，报告表格显示前后比率及百分点变化。

- `reports/report.html` 可离线打开，顶部切换验证集、测试集和复测轮次。点击热力图类别筛选样本。逐题区默认按三字段全对区分改善和退步，可切换到任意指标。
- `reports/report.xlsx` 有 10 张工作表，逐题表按原始顺序展示。疑似数字问题仅筛查回答新增的百分数字符串，可能包含精度或写法差异。它不能识别所有无依据数字，也不能证明模型编造。
- `reports/report.md` 适合快速查看整体和分类对照，末尾附指标说明。

在仓库根目录离线重建报告，无需重新训练或加载 GPU。先关闭 Excel 中已打开的同名文件。以下命令会覆盖派生报告，保留原始回答和评分。

```powershell
uv run --frozen python 03_dpo_alignment/report.py --run dpo_r8_epoch3_lr1e-5
uv run --frozen python 03_dpo_alignment/compare.py
```

第二条命令另外生成 `outputs/comparison.html` 和 `outputs/comparison.xlsx`。HTML 横向对比按集合类型分开，切换指标看各实验的训练参数、用时、显存和得分。多个实验需保持题集和起点可比。原始 CSV、JSON 和对照 Markdown 中的三项旧分数仍保留。

### 11 项指标怎么算

每项分母是所选集合或分类的全部样本数。一个问题计一次，同一组两条问题分别计分。缺失字段或同一标签多次出现会使对应字段判错。规范化字段只按字符串检查，不做语义推断。短语或格式变化请结合原文复核。

|指标|字段|方向|命中条件|
|---|---|---|---|
|偏好命中|`preferred`|高|给定同一问题，模型对 chosen 的总对数概率高于 rejected。平局不计。反映二选一偏好，不保证生成正确。|
|严格全文匹配|`exact`|高|保存的整段回答与 chosen 逐字符一致，含标点、空格和换行。|
|准确率行匹配|`accuracy_line`|高|回答中任意一整行等于 chosen 最后一行。可漏掉单行合并答案，也可能放过矛盾的多行。|
|规范化全文匹配|`normalized_exact`|高|统一全半角、换行、字段冒号附近空格和行首尾空格，字段前的顿号、逗号或分号按换行处理。仍要求字段顺序一致。|
|任务正确|`task_accuracy`|高|任务字段仅出现一次且值与参考一致。去除空白并统一全半角，同义词不自动等价。|
|方法正确|`method_accuracy`|高|方法字段仅出现一次且规范化后与参考一致。简称、释义或额外修饰可能判错。|
|准确率值正确|`accuracy_value`|高|准确率字段仅出现一次，去空白、统一全半角后与参考一致。含百分号、变化方向、精度或“未报告”，不做数值近似。|
|三字段全对|`content_exact`|高|同一道题的任务、方法、准确率三个值都正确。允许顺序或分行不同，另列的额外文字单独计分。|
|三行格式合规|`format_accuracy`|高|恰好三行，依次为任务、方法、准确率，冒号中英文均可，每项非空且各出现一次。只检查结构。|
|疑似多余输出|`extra_output_rate`|低|存在独立非字段文本、首字段前文字、重复字段或另加标签。字段值内部的解释可能漏检。|
|重复字段|`duplicate_field_rate`|低|任一目标标签重复出现，即使值相同也标记。该字段按不正确计。|

前后差值用百分点表示。对高为优的指标，未命中变命中算改善，反向为退步。多余输出和重复字段方向相反。格式合规与内容正确分别计算，例如三项用顿号连成一行时内容可以全部正确，三行格式仍不合规。报告中 1 表示条件成立，0 表示条件不成立。

Loss 是每次参数更新的平均 DPO 损失。移动平均取当前及之前最多 10 步，轮均值为每轮所有步的算术均值，按每轮步数一致划分。训练秒数不含评估，峰值显存为训练阶段 PyTorch 分配的峰值 MiB。损失降低不能单独说明泛化能力提升。

## 已完成的六组 DPO 实验

六组都直接从 Qwen2.5-0.5B-Instruct 开始，Rank 8、学习率 1e-5、β 0.1。下表按原始提示统计微调后命中数。三字段全对和三行格式合规分别判断，不能相加或相乘得到同时满足两项的题数。

| 轮数 | 验证偏好 | 验证内容 | 验证格式 | 测试偏好 | 测试内容 | 测试格式 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 51/60 | 31/60 | 38/60 | 86/100 | 33/100 | 91/100 |
| 2 | 51/60 | 36/60 | 56/60 | 90/100 | 41/100 | 92/100 |
| 3 | 53/60 | 37/60 | 11/60 | 91/100 | 45/100 | 56/100 |
| 4 | 57/60 | 38/60 | 0/60 | 95/100 | 59/100 | 9/100 |
| 5 | 57/60 | 30/60 | 5/60 | 95/100 | 50/100 | 8/100 |
| 6 | 57/60 | 25/60 | 3/60 | 95/100 | 32/100 | 7/100 |

每行对应一次独立训练。使用验证集比较配置，测试列只作已有实验记录。复现全部轮次时逐次指定 `--epochs`，单次训练只保存最后一轮。

## Prompt 对照实验

从仓库根目录运行 [prompt_experiment.py](prompt_experiment.py)。只推理，不训练。默认比较原始指令模型和本项目同底模、未叠加 SFT 的 DPO 权重。使用 GPU 时按原实验使用 FP16 和贪心生成，最多生成 96 个新 Token。

~~~powershell
uv run --frozen python 03_dpo_alignment/prompt_experiment.py --split validation
~~~

先用以下命令快速验证底模和第 4 轮的前两题。去掉 --limit 2 即可跑该组的全部验证题。--run 后可接多个目录名，以空格隔开。

~~~powershell
uv run --frozen python 03_dpo_alignment/prompt_experiment.py --split validation --run dpo_r8_epoch4_lr1e-5 --limit 2
~~~

- [V1](prompts/v1_original.txt) 使用原始问题。[V2](prompts/v2_multiline.txt) 保留任务要求，换成显式分行模板。[V3](prompts/v3_strict.txt) 进一步重写指令，明确禁止多余输出、编造和用逗号或顿号连接字段。所有版本保留摘要和偏好对。V3 同时改变多条要求，无法将差异归因于某一条。
- 默认按设备、集合、题序和样本字段核对旧记录。V1 底模取第一组的 before，适配器取各自的 after。旧记录无法证明权重文件和生成设置未变，若更换过模型、改过推理设置或要严格复测，请追加 --fresh。--cpu 使用 CPU。确定配置后可将 --split validation 改为 --split test。
- 每次在 outputs/prompt_experiment/ 下按集合与时间新建目录，预览带 preview 标记。每个模型分别保存三个 JSON，含预测和评分。每跑完一个模型会刷新本次 comparison.html。打开终端最后打印的文件，切换指标、模型和改善或退步筛选条件。报告不修改训练结果。
- 默认主指标为同一题同时满足三字段全对和三行格式合规的比例。另可查看前述 11 项指标，偏好命中随不同提示重新计算或复用 V1 对应记录。先用验证集选提示，避免反复根据测试集调整。


### 完整验证集结果

以下为本地完整验证实验（`validation_20261225_182123_300652`），排除了两题预览。每格统计同一道题内容和格式同时正确的次数，底模及六组适配器各比较三套提示。

| 模型 | V1 原始 | V2 分行 | V3 严格 |
|---|---:|---:|---:|
| 底模 | 14/60 | 3/60 | 26/60 |
| 1 轮 | 27/60 | 4/60 | 32/60 |
| 2 轮 | 36/60 | 21/60 | 37/60 |
| 3 轮 | 4/60 | 34/60 | 39/60 |
| 4 轮 | 0/60 | 41/60 | 37/60 |
| 5 轮 | 0/60 | 43/60 | 21/60 |
| 6 轮 | 1/60 | 42/60 | 12/60 |

本次最高为第 5 轮配合 V2 的 43/60（71.7%）。同一组权重在 V1 下为 0/60。仅凭原始提示的表现，无法判断模型是否丢失了信息提取能力。第 6 轮配合 V2 只少 1 题，需在独立数据上复核。以上均为验证集观察，不能当作测试集成绩。
