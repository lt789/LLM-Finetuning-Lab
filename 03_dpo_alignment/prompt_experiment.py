"""冻结模型权重，逐题比较三个提示模板。"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from analysis_rules import METRICS, LOW, score

HERE = Path(__file__).resolve().parent
ROOT = HERE / "outputs"
VERSIONS = ("v1_original", "v2_multiline", "v3_strict")
RULES = {"success": ("内容和格式同时正确", "三字段全对且三行格式合规，同一道题须同时满足两项。"), **METRICS}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prompts(rows):
    result = {}
    for version in VERSIONS:
        template = (HERE/"prompts"/(version+".txt")).read_text(encoding="utf-8-sig").strip()
        batch = []
        for row in rows:
            original = row["prompt"]
            header, sep, abstract = original.partition("\n摘要：")
            instructions, marker, _ = header.partition("按“任务：")
            if not sep or not marker or not abstract:
                raise ValueError(f"无法拆分摘要 {row['pair_id']}")
            text = template.format(original=original, instructions=instructions, abstract=abstract)
            if not text.endswith(abstract) or (version == VERSIONS[0] and text != original):
                raise ValueError(f"模板改变了摘要或 V1 原文 {version}")
            batch.append(dict(row, prompt=text))
        result[version] = batch
    return result


def discover(names):
    runs = []
    for record in ROOT.glob("dpo_*/adapter/training.json"):
        run = record.parents[1]
        if names and run.name not in names:
            continue
        meta = load(record)
        if meta.get("sft") or meta["mode"] != "lora":
            print("跳过非直接底模 LoRA", run.name)
            continue
        if not all((record.parent/f).is_file() for f in ("adapter_config.json", "adapter_model.safetensors")):
            raise ValueError(f"权重不完整 {run}")
        runs.append((run, meta))
    missing = set(names or []) - {p.name for p, _ in runs}
    if missing or not runs or len({m["model"] for _,m in runs}) != 1:
        raise ValueError(f"请选择相同底模的完整 DPO 实验。未找到 {sorted(missing)}")
    return sorted(runs, key=lambda item: (item[1]["epochs"], item[0].name))


def cached(path, batch, device, meta):
    if not path.is_file() or meta.get("device") != device:
        return None
    saved = load(path)
    if len(saved) < len(batch):
        return None
    for old, row in zip(saved, batch):
        if any(old.get(k) != v for k, v in row.items()) or "preferred" not in old.get("scores", {}) or "prediction" not in old:
            return None
    return saved[:len(batch)]


def infer(model, tok, batch, title):
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm

    model.eval()
    output = []
    with torch.inference_mode():
        for row in tqdm(batch, desc=title):
            q = tok.apply_chat_template([{"role":"user","content":row["prompt"]}],
                                        tokenize=True, add_generation_prompt=True)
            x = torch.tensor([q], device=model.device)
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True,
                               max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id,
                               temperature=None, top_p=None, top_k=None)
            prediction = tok.decode(y[0,len(q):], skip_special_tokens=True).strip()
            probs = []
            for field in ("chosen", "rejected"):
                ids = q + tok.encode(row[field], add_special_tokens=False) + [tok.eos_token_id]
                ids = torch.tensor([ids], device=model.device)
                logits = model(input_ids=ids[:, :-1]).logits[0,len(q)-1:].float()
                probs.append(-F.cross_entropy(logits, ids[0,len(q):], reduction="sum").item())
            output.append(dict(row, prediction=prediction, scores={"preferred":probs[0]>probs[1]}))
    return output


def save_page(dest, data):
    template = (HERE/"prompt_comparison.html").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (dest/"comparison.html").write_text(template.replace("__DATA__", payload), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation","test"], default="validation")
    parser.add_argument("--run", nargs="+", help="指定一个或多个实验目录名，默认全部")
    parser.add_argument("--limit", type=int, help="只取前 N 题做流程检查")
    parser.add_argument("--fresh", action="store_true", help="重新推理 V1")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")
    runs = discover(args.run)
    rows = [json.loads(line) for line in (HERE/"data"/(args.split+".jsonl")).read_text(
        encoding="utf-8-sig").splitlines() if line.strip()][:args.limit]
    if not rows:
        parser.error("评估集为空")
    batches = prompts(rows)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if not args.cpu and torch.cuda.is_available() else "cpu"
    model_id = runs[0][1]["model"]
    print(model_id, device, args.split, len(rows), "题，底模和", len(runs), "组适配器")
    tok = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, device_map={"":device},
        torch_dtype=torch.float16 if device=="cuda" else torch.float32)
    base.config.use_cache = False
    suffix = f"_preview{args.limit}" if args.limit else ""
    dest = ROOT/"prompt_experiment"/(args.split+suffix+datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    dest.mkdir(parents=True)
    print("结果目录", dest, flush=True)
    data = dict(model=model_id, split=args.split, preview=bool(args.limit), device=device, n=len(rows),
                rules=RULES, low=sorted(LOW), groups=[], versions=VERSIONS)
    folder = "eval" if args.split=="test" else "validation"
    for run, meta in [(None,runs[0][1]), *runs]:
        name = run.name if run else "baseline"
        model = PeftModel.from_pretrained(base, str(run/"adapter")) if run else base
        old = run/folder/"after.json" if run else runs[0][0]/folder/"before.json"
        (dest/name).mkdir()
        for version, batch in batches.items():
            result = None
            if not args.fresh and version == VERSIONS[0]:
                result = cached(old, batch, device, meta)
            source = "复用" if result else "推理"
            if result is None:
                result = infer(model, tok, batch, name+" "+version)
            for row in result:
                values = score(row)
                row["scores"] = dict(success=values["content_exact"] and values["format_accuracy"], **values)
            (dest/name/(version+".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding="utf8")
            counts = {k:sum(r["scores"][k] for r in result) for k in RULES}
            print(name,version,source,"内容与格式均正确", counts["success"],"/",len(rows),flush=True)
            data["groups"].append(dict(name=name, version=version, source=source, counts=counts, rows=result))
        save_page(dest, data)
        if run:
            base = model.unload()
            del model
    print(dest/"comparison.html")


if __name__ == "__main__":
    main()
