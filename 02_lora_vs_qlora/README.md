# 02 · LoRA 和 QLoRA 对照

本目录 data 是项目一星舟身份数据的独立副本，含 24 条训练样本与 3 条测试样本。保留各实验的 adapter/training.json 供权重加载和汇总使用。评分复用 ../01_identity_assistant/evaluate.py。

## 检查微调后的通用能力

正式训练和加载权重的 eval 都会在 3 道身份题外追加 [24 道通用题](../common/generalization.jsonl)，共 27 题。两个项目共用同一份通用题，每个领域 2 题。训练仍只使用 data/train.jsonl。check 会检查题目是否重复。smoke 只用第一道身份题验证计算流程。

- train 在 adapter/ 保存权重、配置和 training.json，在 eval/ 保存 before.json、after.json、answers.csv 和 scores.json。
- eval 在同一权重目录下新建 eval_2/、eval_3/ 等目录，保存 before.json、after.json、answers.csv 和 scores.json。关闭适配器获得同精度底模回答，再启用适配器重测。旧实验记录保持原样。
- 用表格软件打开 answers.csv，筛选“退步”和疑似自介，逐题核对。general_exact 只统计通用题，统一字符宽度并忽略末尾句号或叹号后匹配短答。多写解释、同义答案也可能未匹配。general_intro 统计出现星舟或自我介绍模式的通用回答，可能误报或漏报。身份指标仍只统计身份题。
- 比较不同轮次时固定底模、解码方式和题集。若身份表现提升而原来答对的通用题大量退步或反复出现自我介绍，需进一步检查过拟合或遗忘。小样本不能单独证明过拟合，调参应另设验证集。

## 复现实验

可用 ask --base 或 eval --base 对照原始模型。运行期间不要改数据。固定种子 42、alpha/r=2、学习率和轮数。先训练默认 Rank 8，然后运行下方其余对照。保持各组在同一设备上运行。

在仓库根目录逐行执行。前两条离线运行，train 首次需下载模型或追加 --model 本地模型目录。

```powershell
uv run --frozen python 02_lora_vs_qlora/run.py check
uv run --frozen python 02_lora_vs_qlora/run.py smoke
uv run --frozen python 02_lora_vs_qlora/run.py train
uv run --frozen python 02_lora_vs_qlora/run.py eval
uv run --frozen python 02_lora_vs_qlora/run.py ask --prompt "请介绍一下你自己。"
```

补齐对照组。四位量化命令用 uv 临时引入 bitsandbytes，不修改项目依赖。需要兼容的 GPU 和 CUDA 环境。

```powershell
foreach ($r in 4,16,32) { uv run --frozen python 02_lora_vs_qlora/run.py train --rank $r }
foreach ($r in 8,16) { uv run --frozen --with bitsandbytes==0.46.1 python 02_lora_vs_qlora/run.py train --four --rank $r }
uv run --frozen python 02_lora_vs_qlora/compare.py
```

CSV 分别列出训练前后的各项比率，Markdown 展示训练后的姓名、角色、能力命中率及角色冲突率，以及训练前后的通用短答匹配率和疑似自介率。每项只统计适用题目，角色冲突率越低越好。身份测试集仅 3 题，请结合原始回答解读。

`outputs/comparison.md` 和 `outputs/comparison.csv` 由 compare.py 生成。峰值是 PyTorch 训练阶段分配显存。每组 before 均为该精度的基线。compare.py 读取 adapter/training.json 和首次评估的 eval/scores.json，旧实验缺失的通用指标显示为 —。单独 eval --base 只打印底模结果。四位权重的 eval 和 ask 需相同的 --with 依赖，用 --run 指定目录时自动识别量化。

查看选定实验 eval/ 下的 before.json、after.json 和 scores.json。先逐题阅读再看平均分。记录一次失败案例、修改假设和复测结果。

## 已保存的实验

下表为本地历史记录。GitHub 不包含权重和评估目录，复现时请先训练，再用 `list` 确认实际目录名。身份项显示微调后命中数，短答列显示同一精度下微调前后的匹配数。

| 轮数 | 方法 | 姓名 | 角色 | 能力 | 角色冲突 | 通用短答 | 训练秒数 | 峰值 MiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | QLoRA | 0/2 | 0/1 | 0/1 | 0/3 | 5/24 → 9/24 | 22.3 | 805 |
| 6 | QLoRA | 1/2 | 0/1 | 1/1 | 0/3 | 5/24 → 9/24 | 41.7 | 805 |
| 8 | QLoRA | 2/2 | 1/1 | 1/1 | 0/3 | 5/24 → 7/24 | 54.4 | 805 |
| 9 | QLoRA | 2/2 | 1/1 | 1/1 | 0/3 | 5/24 → 9/24 | 61.9 | 805 |
| 10 | QLoRA | 2/2 | 1/1 | 1/1 | 0/3 | 5/24 → 9/24 | 68.5 | 805 |

以上 5 组为 QLoRA 历史记录。要加载普通 LoRA 的 3 轮配置请先运行上面的普通训练命令。比较量化影响时应固定轮数、Rank、题集和设备，同时查看各自底模的微调前分数。

## 选择保存的权重

在仓库根目录执行。先用 list 核对实际目录名。以下示例需要先完成四位训练。用目录名或参数筛选均可。

```powershell
uv run --frozen python 02_lora_vs_qlora/run.py list
uv run --frozen --with bitsandbytes==0.46.1 python 02_lora_vs_qlora/run.py ask --run qlora_r8_epoch3_lr1e-4 --prompt "请介绍一下你自己。"
uv run --frozen --with bitsandbytes==0.46.1 python 02_lora_vs_qlora/run.py eval --four --rank 8 --epochs 3 --lr 1e-4
```

新训练按方法、Rank、轮数、学习率保存到 outputs，例如 lora_r8_epoch6_lr1e-4。重复训练自动追加 _2、_3，保留旧权重。每次 train 保存最后一轮，想比较不同轮数请分别训练。

--run 接受目录名、完整路径或 adapter 路径，自动读取底模、Rank 和量化方式。省略时默认选 LoRA Rank 8，可用 --four、--rank、--epochs、--lr 筛选。多个结果符合时按 adapter/training.json 修改时间取最新一组，无匹配则报错。精确复现请用 --run。
