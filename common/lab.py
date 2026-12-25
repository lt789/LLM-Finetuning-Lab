"""共享训练流程。每个项目的 run.py 提供各自的数据路径和评分规则。"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]


def dataset(folder, dpo, extra_test=None):
    splits = []
    seen = set()
    keys = ["prompt", "chosen", "rejected"] if dpo else ["prompt", "answer"]
    paths = [folder/"data"/"train.jsonl", folder/"data"/"test.jsonl"]
    if dpo:
        paths.insert(1, folder/"data"/"validation.jsonl")
        keys.extend(["category", "pair_id"])
    pair_splits = {}
    if extra_test:
        paths.append(extra_test)
    for path in paths:
        rows = []
        for line, text in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not text.strip():
                continue
            row = json.loads(text)
            if path == extra_test and (row.get("category") != "general" or not row.get("domain")):
                raise ValueError(f"{path}:{line} 缺少通用题类别或领域")
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in keys) or row["prompt"] in seen:
                raise ValueError(f"{path}:{line} 空字段或重复问题")
            if dpo and row["chosen"] == row["rejected"]:
                raise ValueError(f"{path}:{line} 偏好对相同")
            if dpo and pair_splits.setdefault(row["pair_id"], path) != path:
                raise ValueError(f"{path}:{line} 同一 pair_id 跨集合")
            seen.add(row["prompt"])
            rows.append(row)
        if not rows:
            raise ValueError(f"{path} 没有样本")
        splits.append(rows)
        print(path.stem, len(rows))
    if extra_test:
        train, identity, general = splits
        return train, identity + general
    return splits


def save_pair(folder, before, after):
    """按相同题目并排保存预测，保留 JSON 中的完整打分信息。"""
    for name, rows in (("before", before), ("after", after)):
        (folder/f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    with (folder/"answers.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["领域", "问题", "参考答案", "微调前", "微调后", "短答变化", "微调前疑似自介", "微调后疑似自介"])
        for a, b in zip(before, after, strict=True):
            if a["prompt"] != b["prompt"]:
                raise ValueError("前后问题不一致")
            old, new = a["scores"], b["scores"]
            change = ""
            if "general_exact" in old:
                change = {(True, True): "保持匹配", (True, False): "退步", (False, True): "改善",
                          (False, False): "均未匹配"}[old["general_exact"], new["general_exact"]]
            writer.writerow([a.get("domain", "身份"), a["prompt"], a["answer"], a["prediction"],
                             b["prediction"], change, old.get("general_intro", ""), new.get("general_intro", "")])


def tiny_model():
    # 随机小模型只验证计算路径，所有任务使用相同的字符表。
    from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers
    chars = sorted(set("".join(p.read_text(encoding="utf8") for p in ROOT.glob("0*/data/*.jsonl"))))
    vocab = {c: i for i, c in enumerate(["<pad>", "<end>", "<unk>"] + chars)}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>",
                                  eos_token="<end>", unk_token="<unk>")
    tok.chat_template = "{{ messages[0]['content'] }}=>"
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                       num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                       eos_token_id=1, pad_token_id=0, max_position_embeddings=512)
    return tok, Qwen2ForCausalLM(cfg)



def run_name(mode, rank, epochs, lr):
    from decimal import Decimal
    if not Decimal(str(lr)).is_finite():
        raise ValueError("学习率必须是有限数")
    mantissa, exponent = format(Decimal(str(lr)).normalize(), "e").split("e")
    return f"{mode}_r{rank}_epoch{epochs}_lr{mantissa}e{int(exponent)}"


def next_output(root, name):
    path = root / name
    index = 1
    while path.exists():
        index += 1
        path = root / f"{name}_{index}"
    return path


def training_record(path):
    record = path/"adapter"/"training.json"
    return record if record.is_file() else path/"metrics.json"


def available_runs(root, requested=None):
    """按保存时间倒序读取元数据，兼容不带学习率的旧目录。"""
    if requested:
        path = Path(requested)
        if not path.is_absolute() and len(path.parts) == 1:
            path = root / path
        if path.name == "adapter":
            path = path.parent
        paths = [path]
    else:
        paths = sorted((p for p in root.glob("*") if training_record(p).is_file()),
                       key=lambda p: (training_record(p).stat().st_mtime_ns, p.name), reverse=True)
    for path in paths:
        adapter = path / "adapter"
        record = training_record(path)
        if not all(f.is_file() for f in (record, adapter/"adapter_config.json",
                                         adapter/"adapter_model.safetensors")):
            continue
        try:
            info = json.loads(record.read_text(encoding="utf-8-sig"))
            if not isinstance(info, dict) or not {"model","mode","rank"} <= info.keys():
                raise ValueError("缺少模型、模式或 Rank")
        except ValueError as exc:
            print("跳过异常记录", path, exc)
            continue
        yield path, info


def select_run(root, requested=None, mode="lora", rank=8, epochs=None, lr=None):
    filters = {"epochs": epochs, "lr": lr}
    if not requested:
        filters.update(mode=mode, rank=rank)
    for path, info in available_runs(root, requested):
        if all(value is None or info.get(key) == value for key, value in filters.items()):
            return path, info
    raise ValueError(f"没有匹配的完整权重 {requested or filters}。运行 list 查看可选目录。")


def main(folder, grade, data_folder=None, dpo=False, summarize=None, allow_base=False, extra_test=None, report=None, finish=None):
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["list", "check", "smoke", "train", "eval", "ask"])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--rank", type=int)
    p.add_argument("--epochs", type=int, help="训练轮数或筛选已保存的轮数")
    p.add_argument("--lr", type=float, help="训练学习率或筛选已保存的学习率")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--four", action="store_true")
    p.add_argument("--prompt")
    p.add_argument("--sft", type=Path, help="可选的 SFT adapter 路径")
    p.add_argument("--run", "--folder", help="ask/eval 加载的结果目录名或路径")
    if allow_base:
        p.add_argument("--base", action="store_true", help="ask/eval 只加载原始模型，不使用 LoRA")
    if dpo:
        p.add_argument("--split", choices=["validation", "test", "both"], default="both",
                       help="train/eval 评估范围，调参时选择 validation")
    args = p.parse_args()
    use_base = allow_base and args.base
    if use_base:
        if args.action not in ("ask", "eval"):
            p.error("--base 仅用于 ask 和 eval")
        if args.four or any(x is not None for x in (args.run, args.rank, args.epochs, args.lr, args.sft)):
            p.error("--base 不能与适配器或训练参数一起使用")
    if args.rank is None:
        args.rank = 8
    root = folder / "outputs"
    if args.action == "list":
        runs = list(available_runs(root))
        if not runs:
            print("当前项目没有完整权重，请先运行 train")
        for path, info in runs:
            print(f"{path.name} | {info['mode']} | rank={info['rank']} | "
                  f"epochs={info.get('epochs')} | lr={info.get('lr')} | {info['model']}")
            if dpo:
                print("  SFT", info.get("sft"))
        return
    if args.action != "ask":
        splits = dataset(data_folder or folder, dpo, extra_test)
        train, test = splits[0], splits[-1]
        if dpo:
            evaluation_sets = {"validation": splits[1], "eval": test}
            if args.split != "both":
                key = "eval" if args.split == "test" else "validation"
                evaluation_sets = {key: evaluation_sets[key]}
        for row in (item for split in splits for item in split):
            grade(row, row["chosen" if dpo else "answer"])
    if args.action == "check":
        return
    if args.action in ("train", "smoke"):
        if args.epochs is None:
            args.epochs = 3
        if args.lr is None:
            args.lr = 1e-5 if dpo else 1e-4
    if any(x is not None and x <= 0 for x in (args.rank, args.epochs, args.lr)):
        p.error("rank、epochs 和 lr 必须为正")
    smoke = args.action == "smoke"
    training = args.action in ("train", "smoke")
    mode = "qlora" if args.four else "lora"
    if args.run and args.action not in ("ask", "eval"):
        p.error("--run 仅用于 ask 和 eval")
    if args.action == "ask" and not args.prompt:
        p.error("请用 --prompt 传入完整问题")
    if args.action == "train":
        out = next_output(root, run_name("dpo" if dpo else mode, args.rank, args.epochs, args.lr))
        print("本次结果目录", out)
        if dpo:
            print("DPO 起点", args.sft or args.model)
    elif use_base:
        print("原始模型（未加载 LoRA）", args.model)
    elif not training:
        try:
            out, saved = select_run(root, args.run, mode, args.rank, args.epochs, args.lr)
        except ValueError as exc:
            p.error(str(exc))
        args.model = saved["model"]
        args.rank, args.four = saved["rank"], saved["mode"] == "qlora"
        if dpo:
            if saved.get("sft"):
                args.sft = args.sft or Path(saved["sft"])
            elif args.sft:
                p.error("本次 DPO 直接从底模训练，不能额外加载 SFT")
            print("DPO 起点", args.sft or args.model)
        print("训练参数", saved["mode"], "Rank", args.rank, "epochs", saved.get("epochs"), "lr", saved.get("lr"))
        print("加载适配器", (out / "adapter").resolve())
    if dpo and args.sft and not smoke and not (args.sft/"adapter_config.json").exists():
        p.error("请用 --sft 指定有效的 adapter 目录")
    torch.manual_seed(42)
    rng = random.Random(42)
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if args.four and (device == "cpu" or dpo or smoke):
        p.error("--four 用于 GPU 正式 SFT，需安装 bitsandbytes")
    print(device, "随机小模型" if smoke else args.model)
    if smoke:
        train, test = train[:2], test[:1]
        if dpo:
            evaluation_sets = {key: data[:1] for key, data in evaluation_sets.items()}
        tok, base = tiny_model()
        base.to(device)
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        options = dict(device_map={"": device}, torch_dtype=torch.float16 if device=="cuda" else torch.float32)
        if args.four:
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        base = AutoModelForCausalLM.from_pretrained(args.model, **options)
        if dpo and args.sft:
            base = PeftModel.from_pretrained(base, str(args.sft)).merge_and_unload()
            # PEFT 0.15 合并后会保留旧配置。移除元数据，再创建独立的 DPO 适配器。
            if hasattr(base, "peft_config"):
                del base.peft_config
        if args.four and training:
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    base.config.use_cache = False
    if training:
        config = LoraConfig(task_type="CAUSAL_LM", r=args.rank, lora_alpha=2*args.rank,
                            target_modules=["q_proj", "v_proj"], lora_dropout=0.0)
        model = get_peft_model(base, config)
        model.print_trainable_parameters()
    elif use_base:
        model = base
    else:
        model = PeftModel.from_pretrained(base, str(out/"adapter"))

    def prefix(prompt):
        return tok.apply_chat_template([{"role":"user", "content":prompt}],
                                       tokenize=True, add_generation_prompt=True)

    def score(row, key):
        # 自回归预测向左移一位，仅计算回答和结束符的概率。
        q = prefix(row["prompt"])
        ans = tok.encode(row[key], add_special_tokens=False) + [tok.eos_token_id]
        if len(q) + len(ans) > 256:
            raise ValueError("训练样本超过 256 tokens，请缩短或调整上限")
        ids = torch.tensor([q + ans], device=device)
        logits = model(input_ids=ids[:, :-1]).logits[0, len(q)-1:].float()
        return -F.cross_entropy(logits, ids[0, len(q):], reduction="sum" if dpo else "mean")

    def margin(row):
        return score(row, "chosen") - score(row, "rejected")

    @torch.no_grad()
    def answer(prompt):
        model.eval()
        x = torch.tensor([prefix(prompt)], device=device)
        y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True,
                           max_new_tokens=3 if smoke else 96, do_sample=False,
                           pad_token_id=tok.eos_token_id, temperature=None, top_p=None, top_k=None)
        return tok.decode(y[0, x.size(1):], skip_special_tokens=True).strip()

    def progress(items, title):
        if not dpo or smoke:
            return items
        from tqdm import tqdm
        return tqdm(items, desc=title, dynamic_ncols=True, mininterval=0.5)

    @torch.no_grad()
    def evaluate(examples=None, title="评估"):
        if examples is None:
            examples = test
        rows = []
        for row in progress(examples, title):
            text = answer(row["prompt"])
            scores = grade(row, text)
            if dpo:
                scores["preferred"] = float(margin(row)) > 0
            rows.append(dict(**row, prediction=text, scores=scores))
        if summarize is not None:
            rates = summarize(rows)
        else:
            rates = {k: sum(r["scores"][k] for r in rows)/len(rows) for k in rows[0]["scores"]}
        if not dpo or smoke:
            print(rates)
        return rows, rates

    if args.action == "ask":
        print(answer(args.prompt))
        return
    def evaluate_dpo(stage):
        results = {}
        for key, examples in evaluation_sets.items():
            title = stage + ("验证集" if key=="validation" else "测试集")
            results[key] = evaluate(examples, title)
        return results

    def save_dpo_pairs(baseline, tuned):
        for key, (rows, rates) in baseline.items():
            dest = next_output(out, key)
            dest.mkdir()
            report(dest, rows, tuned[key][0], {"before": rates, "after": tuned[key][1]})
            print("本次对照", dest)

    if args.action == "eval":
        if dpo:
            with model.disable_adapter():
                baseline = evaluate_dpo("微调前 · ")
            save_dpo_pairs(baseline, evaluate_dpo("微调后 · "))
            if finish:
                finish(out)
            return
        if extra_test and not use_base:
            with model.disable_adapter():
                before, initial = evaluate()
            after, final = evaluate()
            dest = next_output(out, "eval")
            dest.mkdir()
            save_pair(dest, before, after)
            (dest/"scores.json").write_text(json.dumps(dict(before=initial, after=final), indent=2), encoding="utf8")
            print("本次对照", dest)
        else:
            after, _ = evaluate()
        print(json.dumps(after, ensure_ascii=False, indent=2))
        return
    if dpo:
        baseline = evaluate_dpo("微调前 · ")
    else:
        before, initial = evaluate()
    # 新增 LoRA 的 B 初始为零，缓存初始参考模型的偏好差，避免再加载一份模型。
    if dpo:
        with torch.no_grad():
            for row in progress(train, "参考模型 · 偏好分数"):
                row["reference"] = float(margin(row))
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = [v for v in model.parameters() if v.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    start = time.perf_counter()
    for epoch in range(1 if smoke else args.epochs):
        rng.shuffle(train)
        batches = progress(range(0, len(train), 4), f"DPO · 轮次 {epoch+1}/{args.epochs}")
        for pos in batches:
            batch = train[pos:pos+4]
            opt.zero_grad(set_to_none=True)
            value = 0
            for row in batch:
                if dpo:
                    loss = -F.logsigmoid(0.1 * (margin(row) - row["reference"]))
                else:
                    loss = -score(row, "answer")
                value += loss.item()/len(batch)
                (loss/len(batch)).backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            if smoke and not float(norm) > 0:
                raise RuntimeError("没有有效梯度")
            opt.step()
            history.append(value)
            if dpo and not smoke:
                info = dict(step=len(history), loss=f"{value:.4f}", avg=f"{sum(history)/len(history):.4f}")
                if device == "cuda":
                    info["MiB"] = round(torch.cuda.memory_allocated()/2**20)
                batches.set_postfix(info, refresh=False)
            else:
                print(f"epoch {epoch+1} | step {len(history)} | loss {value:.5f}")
    if device == "cuda":
        torch.cuda.synchronize()
    metrics = dict(model=args.model, sft=str(args.sft.resolve()) if args.sft else None, mode=mode, rank=args.rank,
                   epochs=args.epochs, lr=args.lr, device=device, loss=history,
                   trainable=sum(v.numel() for v in params), seconds=time.perf_counter()-start,
                   peak_MiB=torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None)
    model.gradient_checkpointing_disable()
    if dpo:
        tuned = evaluate_dpo("微调后 · ")
        metrics.update(objective="dpo", beta=0.1, split=args.split)
    else:
        after, final = evaluate()
        metrics.update(before=initial, after=final)
    if smoke:
        print("SMOKE OK | 仅验证训练流程，未保存模型")
        return
    out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(out/"adapter"))
    if dpo:
        save_dpo_pairs(baseline, tuned)
        (out/"adapter"/"training.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(out)
        if finish:
            finish(out)
        return
    if extra_test:
        dest = out/"eval"
        dest.mkdir()
        save_pair(dest, before, after)
        scores = {k: metrics.pop(k) for k in ("before", "after")}
        (dest/"scores.json").write_text(json.dumps(scores, indent=2), encoding="utf8")
        (out/"adapter"/"training.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
        print(out)
        return
    records = {"metrics": metrics, "before": before, "after": after}
    for name, obj in records.items():
        (out/f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    print(out)

