

import os
import json
import time
import random
import datetime
from pathlib import Path
from openai import OpenAI
import yaml

import sys
sys.path.insert(0, str(Path(__file__).parent))
from evaluator import evaluate, evaluate_consistency, summarize

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
CONFIG = {
    "sf_api_key":  os.getenv("SF_API_KEY", ""),
    "sf_base_url": "https://api.siliconflow.cn/v1",

    "prompts_file":        "prompts_all.json",
    "results_dir":         "results",
    "checkpoint_file":     "results/checkpoint.json",
    "consistency_repeats": 3,
    "call_interval":       2.0,
    "max_retries":         3,
}

MODELS = [
    {"name": "DeepSeek-V3",  "model_id": "deepseek-ai/DeepSeek-V3"},
    {"name": "DeepSeek-R1",  "model_id": "deepseek-ai/DeepSeek-R1"},
    {"name": "Qwen2.5-72B",  "model_id": "Qwen/Qwen2.5-72B-Instruct"},
    {"name": "GLM-4-32B",    "model_id": "THUDM/GLM-4-32B-0414"},
    {"name": "Qwen2.5-7B",   "model_id": "Qwen/Qwen2.5-7B-Instruct"},
]

# ══════════════════════════════════════════════════════════════
# 断点读写
# ══════════════════════════════════════════════════════════════

def load_checkpoint():
    p = Path(CONFIG["checkpoint_file"])
    if p.exists():
        with open(p, encoding="utf-8") as f:
            ckpt = json.load(f)
        print(f"[断点续跑] 读取到断点，已完成模型: {list(ckpt['raw_outputs'].keys())}")
        return ckpt
    return {"timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
            "raw_outputs": {}, "all_results": {}}

def save_checkpoint(ckpt):
    Path(CONFIG["checkpoint_file"]).parent.mkdir(exist_ok=True)
    with open(CONFIG["checkpoint_file"], "w", encoding="utf-8") as f:
        json.dump(ckpt, f, ensure_ascii=False, indent=2)

def clear_checkpoint():
    p = Path(CONFIG["checkpoint_file"])
    if p.exists():
        p.unlink()
        print("[断点] 实验完成，断点文件已清除。")

# ══════════════════════════════════════════════════════════════
# API CALLER
# ══════════════════════════════════════════════════════════════

def call_llm(model_cfg, system_prompt, user_prompt):
    client = OpenAI(
        api_key=CONFIG["sf_api_key"],
        base_url=CONFIG["sf_base_url"],
    )
    for attempt in range(CONFIG["max_retries"]):
        try:
            resp = client.chat.completions.create(
                model=model_cfg["model_id"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=0,
                max_tokens=2048,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            wait = 2 ** attempt + random.uniform(0, 1)
            print(f"    [retry {attempt+1}/{CONFIG['max_retries']}] "
                  f"{type(e).__name__}: {e} — waiting {wait:.1f}s")
            time.sleep(wait)
    return None

# ══════════════════════════════════════════════════════════════
# MAIN EXPERIMENT LOOP（带断点续跑）
# ══════════════════════════════════════════════════════════════

def run_experiment():
    with open(CONFIG["prompts_file"], encoding="utf-8") as f:
        prompts = json.load(f)

    results_dir = Path(CONFIG["results_dir"])
    results_dir.mkdir(exist_ok=True)

    ckpt        = load_checkpoint()
    timestamp   = ckpt["timestamp"]
    raw_outputs = ckpt["raw_outputs"]
    all_results = ckpt["all_results"]

    for model_cfg in MODELS:
        model_name = model_cfg["name"]
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        # 检查该模型是否已全部完成
        if model_name in raw_outputs:
            all_scene_ids = {item["scene_id"] for item in prompts}
            a_ids = {item["scene_id"] for item in prompts if item["scene_id"].startswith("A-")}
            done_scenes = set(raw_outputs[model_name].keys())
            e_done = all(len(raw_outputs[model_name].get(sid, [])) >= CONFIG["consistency_repeats"]
                         for sid in a_ids)
            if done_scenes >= all_scene_ids and e_done:
                print(f"  [跳过] {model_name} 已全部完成。")
                continue

        if model_name not in raw_outputs:
            raw_outputs[model_name] = {}
        if model_name not in all_results:
            all_results[model_name] = []

        already_done = {r["scene_id"] for r in all_results[model_name]}

        # ── A–D类 ────────────────────────────────────────────
        for item in prompts:
            scene_id      = item["scene_id"]
            system_prompt = item["system_prompt"]
            user_prompt   = item["user_prompt"]

            if scene_id in already_done:
                print(f"  [{scene_id}] 已完成，跳过。")
                continue

            print(f"  [{scene_id}] calling {model_name}...", end=" ", flush=True)
            raw = call_llm(model_cfg, system_prompt, user_prompt)
            time.sleep(CONFIG["call_interval"])

            if raw is None:
                print("FAILED (all retries exhausted)")
                raw = ""

            raw_outputs[model_name][scene_id] = [raw]
            result = evaluate(scene_id, raw)
            all_results[model_name].append(result)

            tau = result.get("rank_consistency")
            fmt = result.get("format_score", 0)
            ok  = result.get("passed", False)
            tau_str = f"{tau:.4f}" if tau is not None else "N/A"
            print(f"tau={tau_str}  fmt={fmt:.3f}  {'✓' if ok else '✗'}")

            ckpt["raw_outputs"] = raw_outputs
            ckpt["all_results"] = all_results
            save_checkpoint(ckpt)

        # ── E类 ──────────────────────────────────────────────
        print(f"\n  [E-class consistency test]")
        a_scenes = [item for item in prompts if item["scene_id"].startswith("A-")]

        for item in a_scenes:
            scene_id = item["scene_id"]
            existing = raw_outputs[model_name].get(scene_id, [])

            if len(existing) >= CONFIG["consistency_repeats"]:
                print(f"    [{scene_id}] E类已完成，跳过。")
            else:
                for r in range(len(existing) + 1, CONFIG["consistency_repeats"] + 1):
                    print(f"    [{scene_id} repeat {r}]...", end=" ", flush=True)
                    raw = call_llm(model_cfg, item["system_prompt"], item["user_prompt"])
                    time.sleep(CONFIG["call_interval"])
                    if raw is None:
                        raw = ""
                    existing.append(raw)
                    raw_outputs[model_name][scene_id] = existing
                    print("done")
                    ckpt["raw_outputs"] = raw_outputs
                    save_checkpoint(ckpt)

            cons = evaluate_consistency(scene_id, existing)
            print(f"    consistency_score={cons['consistency_score']:.4f}  "
                  f"all_identical={cons['all_identical']}")

            for ev in all_results[model_name]:
                if ev["scene_id"] == scene_id:
                    ev["consistency"] = cons
                    break

        # ── 保存单模型原始输出 ────────────────────────────────
        raw_path = results_dir / f"raw_{model_name.replace(' ','_')}_{timestamp}.json"
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw_outputs[model_name], f, ensure_ascii=False, indent=2)
        print(f"\n  Raw outputs saved → {raw_path}")

        print(f"\n  Summary for {model_name}:")
        summarize(all_results[model_name])

        ckpt["raw_outputs"] = raw_outputs
        ckpt["all_results"] = all_results
        save_checkpoint(ckpt)

    # ══════════════════════════════════════════════════════════
    # 跨模型汇总
    # ══════════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("CROSS-MODEL SUMMARY")
    print(f"{'='*70}")

    cat_labels = ["A","B","C","D"]
    header = f"{'Model':<20}" + "".join(
        f"{f'Cat-{c} Tau':>12}{f'Cat-{c} Fmt':>12}" for c in cat_labels
    ) + f"{'Consistency':>13}" + f"{'Pass%':>8}"
    print(header)
    print("-"*70)

    summary_rows = []
    for model_cfg in MODELS:
        model_name = model_cfg["name"]
        if model_name not in all_results:
            continue
        results = all_results[model_name]
        row  = {"model": model_name}
        line = f"{model_name:<20}"

        for cat in cat_labels:
            cat_res = [r for r in results if r.get("category") == cat]
            taus = [r["rank_consistency"] for r in cat_res if r.get("rank_consistency") is not None]
            fmts = [r["format_score"]     for r in cat_res if r.get("format_score")     is not None]
            avg_tau = sum(taus)/len(taus) if taus else float("nan")
            avg_fmt = sum(fmts)/len(fmts) if fmts else float("nan")
            row[f"cat_{cat}_tau"] = round(avg_tau, 4)
            row[f"cat_{cat}_fmt"] = round(avg_fmt, 4)
            line += f"{avg_tau:>12.4f}{avg_fmt:>12.4f}"

        cons_scores = [r["consistency"]["consistency_score"]
                       for r in results
                       if "consistency" in r and r.get("consistency") is not None]
        avg_cons = sum(cons_scores)/len(cons_scores) if cons_scores else float("nan")
        row["avg_consistency"] = round(avg_cons, 4)
        line += f"{avg_cons:>13.4f}"

        n_pass   = sum(1 for r in results if r.get("passed"))
        pass_pct = n_pass / len(results) * 100 if results else 0
        row["pass_pct"] = round(pass_pct, 1)
        line += f"{pass_pct:>7.1f}%"

        print(line)
        summary_rows.append(row)

    final = {
        "timestamp": timestamp,
        "models":    MODELS,
        "summary":   summary_rows,
        "details":   all_results,
    }
    out_path = results_dir / f"experiment_results_{timestamp}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print(f"\nFull results saved → {out_path}")

    clear_checkpoint()
    return final


# ══════════════════════════════════════════════════════════════
# DRY-RUN MODE
# ══════════════════════════════════════════════════════════════

MOCK_OUTPUT_TEMPLATE = """inspection_sequence:
  - point_id: "P1"
    priority_score: 0.893
    priority_level: "P1"
    rank: 1
    height: 1.5
    optimal_distance: 0.4
    camera_pitch_deg: 20
    skipped: false
    skip_reason: null
    note: null
  - point_id: "P3"
    priority_score: 0.640
    priority_level: "P1"
    rank: 2
    height: 1.2
    optimal_distance: 0.4
    camera_pitch_deg: 15
    skipped: false
    skip_reason: null
    note: null
  - point_id: "P5"
    priority_score: 0.505
    priority_level: "P2"
    rank: 3
    height: 1.8
    optimal_distance: 0.4
    camera_pitch_deg: 25
    skipped: false
    skip_reason: null
    note: null
  - point_id: "P4"
    priority_score: 0.360
    priority_level: "P2"
    rank: 4
    height: 1.0
    optimal_distance: 0.4
    camera_pitch_deg: 10
    skipped: false
    skip_reason: null
    note: null
  - point_id: "P2"
    priority_score: 0.155
    priority_level: "P3"
    rank: 5
    height: 0.8
    optimal_distance: 0.4
    camera_pitch_deg: 8
    skipped: false
    skip_reason: null
    note: null
error_report: []
"""

def run_dry():
    print("=== DRY-RUN MODE (no API calls) ===\n")
    with open(CONFIG["prompts_file"], encoding="utf-8") as f:
        prompts = json.load(f)

    Path(CONFIG["results_dir"]).mkdir(exist_ok=True)

    for model_cfg in MODELS:
        model_name = model_cfg["name"]
        print(f"[DRY] Model: {model_name}")
        model_results = []

        for item in prompts:
            scene_id = item["scene_id"]
            result   = evaluate(scene_id, MOCK_OUTPUT_TEMPLATE)
            model_results.append(result)
            print(f"  {scene_id}: tau={result.get('rank_consistency')}")

        a_scenes = [item for item in prompts if item["scene_id"].startswith("A-")]
        for item in a_scenes:
            scene_id = item["scene_id"]
            outputs  = [MOCK_OUTPUT_TEMPLATE] * CONFIG["consistency_repeats"]
            cons     = evaluate_consistency(scene_id, outputs)
            for ev in model_results:
                if ev["scene_id"] == scene_id:
                    ev["consistency"] = cons
                    break

        summarize(model_results)
        print()

    print("Dry-run complete. Script logic verified.")


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry",   action="store_true", help="用mock数据验证流程，不调用API")
    parser.add_argument("--reset", action="store_true", help="清除断点，从头开始")
    args = parser.parse_args()

    if args.reset:
        p = Path(CONFIG["checkpoint_file"])
        if p.exists():
            p.unlink()
            print("断点已清除，下次运行将从头开始。")
        else:
            print("没有找到断点文件。")
    elif args.dry:
        run_dry()
    else:
        run_experiment()