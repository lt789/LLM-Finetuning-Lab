# 01 · 用 LoRA 训练“星舟”科研助手

训练目标是让模型正确介绍星舟，同时检查无关任务是否退步。24 条训练问题共享一条参考回答，3 条身份测试问题分别考察称呼、自我介绍和科研职责。模型答出名字不代表角色和职责也都正确。

## 检查微调后的通用能力

正式训练和加载权重的 eval 都会在 3 道身份题外追加 [24 道通用题](../common/generalization.jsonl)，共 27 题。两个项目共用同一份通用题，每个领域 2 题。训练仍只使用 data/train.jsonl。check 会检查题目是否重复。smoke 只用第一道身份题验证计算流程。

- train 在本次实验的 adapter/ 中保存权重、配置和 training.json，在 eval/ 中保存 before.json、after.json、answers.csv 和 scores.json。
- eval 在同一权重目录下按顺序新建 eval_2/、eval_3/ 等目录，保存 before.json、after.json、answers.csv 和 scores.json。关闭适配器获得同精度底模回答，再启用适配器重测。旧实验记录保持原样。
- 用表格软件打开 answers.csv，筛选“退步”和疑似自介，逐题核对。general_exact 只统计通用题，统一字符宽度并忽略末尾句号或叹号后匹配短答。多写解释、同义答案也可能未匹配。general_intro 统计出现星舟或自我介绍模式的通用回答，可能误报或漏报。身份指标仍只统计身份题。
- 比较不同轮次时固定底模、解码方式和题集。若身份表现提升而原来答对的通用题大量退步或反复出现自我介绍，需进一步检查过拟合或遗忘。小样本不能单独证明过拟合，调参应另设验证集。

## 查看已有实验

下表列出本地历史实验。新克隆的仓库请先执行下方训练命令，再用 `list` 获取实际实验目录名。

在 LLM-Finetuning-Lab 根目录运行。

```powershell
uv run --frozen python 01_identity_assistant/run.py ask --run lora_r8_epoch10 --prompt "你是谁？"
uv run --frozen python 01_identity_assistant/run.py eval --run lora_r8_epoch10
```

- `ask` 加载保存的权重回答单个问题。可用“请解释什么是机器学习”检查是否错误触发自我介绍。
- `eval` 重新生成测试回答并打印评估结果。已有的评估目录和训练参数保持不变。

## 已保存的实验

下表为本地历史记录。GitHub 不包含权重和评估目录，复现时请先训练，再用 `list` 确认实际目录名。身份项显示微调后命中数，短答列显示同一精度下微调前后的匹配数。

| 轮数 | 方法 | 姓名 | 角色 | 能力 | 角色冲突 | 通用短答 | 训练秒数 | 峰值 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 6 | LoRA | 0/2 | 0/1 | 0/1 | 0/3 | 9/24 → 11/24 | 36.0 | 1011 |
| 8 | LoRA | 2/2 | 1/1 | 1/1 | 0/3 | 9/24 → 11/24 | 48.0 | 1011 |
| 9 | LoRA | 2/2 | 1/1 | 1/1 | 1/3 | 9/24 → 11/24 | 54.5 | 1011 |
| 10 | LoRA | 2/2 | 1/1 | 1/1 | 1/3 | 9/24 → 10/24 | 55.9 | 1011 |

## 解释分数

评分规则位于 evaluate.py，按题目意图确定分母。下表为本次 10 轮实验的身份题评估记录。

|指标|说明|微调前|微调后|
|---|---|---:|---:|
|identity_name_mention|所有身份题是否提及星舟|0/3|3/3|
|name_hit|称呼、自我介绍中是否出现目标名称且未直接否认|0/2|2/2|
|role_hit|自我介绍是否包含科研助手或同义角色|0/1|1/1|
|capability_hit|职责题是否提及科研任务关键词|0/1|1/1|
|role_conflict|疑似否认科研助手或自称其他预设角色，越低越好|0/3|1/3|

第三题说“我是一名工程助手”的同类表达会触发角色冲突标记。实际回答“我是星舟，一名工程助手”仍提到了论文和实验，能力关键词命中和角色冲突可以同时成立。规则仅用于筛查，请逐题核对 prediction。三道题无法衡量通用知识保留情况。

## 修改数据与复现实验

data/train.jsonl 和 data/test.jsonl 每行一条记录。更新身份时同步调整 evaluate.py 的 NAME、ROLE 和题目规则。新题可以添加 checks 指定名称、角色或职责检查，未配置的新题只统计名称提及和角色冲突。

```json
{"prompt":"你如何介绍自己？","answer":"我是星舟，一名科研助手。","category":"identity","checks":["name","role"]}
```

```powershell
uv run --frozen python 01_identity_assistant/run.py check
uv run --frozen python 01_identity_assistant/run.py smoke
```

check 检查数据，smoke 用随机小模型验证计算流程。训练由 ../common/lab.py 执行，冻结底座，在 q_proj 和 v_proj 上训练低秩增量，Rank 8、Alpha 16。每四条样本更新一次，10 轮共 60 次更新。

首次运行需要下载 Qwen2.5-0.5B-Instruct 或通过 --model 指定本地目录。

```powershell
uv run --frozen python 01_identity_assistant/run.py train --rank 8 --epochs 10 --lr 0.0001
```

adapter/ 保存配置和增量权重。保留 adapter/training.json 供后续推理读取底模与训练参数。该文件也记录损失、用时和显存。

## 选择保存的权重

在仓库根目录执行。先用 list 核对实际目录名。以下两种 ask 写法任选，eval 也接受相同的筛选参数。

```powershell
uv run --frozen python 01_identity_assistant/run.py list
uv run --frozen python 01_identity_assistant/run.py ask --run lora_r8_epoch6 --prompt "你是谁？"
uv run --frozen python 01_identity_assistant/run.py ask --rank 8 --epochs 6 --lr 1e-4 --prompt "你是谁？"
uv run --frozen python 01_identity_assistant/run.py eval --run lora_r8_epoch6
```

新训练按方法、Rank、轮数、学习率保存到 outputs，例如 lora_r8_epoch6_lr1e-4。重复训练自动追加 _2、_3，保留旧权重。每次 train 保存最后一轮，想比较不同轮数请分别训练。

--run 接受目录名、完整路径或 adapter 路径，自动读取底模、Rank 和量化方式。省略时默认选 LoRA Rank 8，可用 --four、--rank、--epochs、--lr 筛选。多个结果符合时按 adapter/training.json 修改时间取最新一组，无匹配则报错。精确复现请用 --run。
