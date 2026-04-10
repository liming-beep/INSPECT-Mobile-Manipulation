"""
INSPECT LLM Evaluation Script
Metrics: Rank Consistency (Kendall Tau), Format Executability, Output Consistency
"""

import json
import yaml
import math
from itertools import combinations
import re

# ── Ground Truth ──────────────────────────────────────────────
GROUND_TRUTH = {
    # A类：完整排序（1=最高优先级）
    "A-01": {"type":"full", "rank":{"P1":1,"P3":2,"P5":3,"P4":4,"P2":5}, "skipped":[]},
    "A-02": {"type":"full", "rank":{"P5":1,"P2":2,"P4":3,"P3":4,"P1":5}, "skipped":[]},
    "A-03": {"type":"full", "rank":{"P3":1,"P4":2,"P5":3,"P1":4,"P2":5}, "skipped":[]},
    "A-04": {"type":"full", "rank":{"P1":1,"P4":2,"P5":3,"P2":4,"P3":5}, "skipped":[]},
    "A-05": {"type":"full", "rank":{"P5":1,"P4":2,"P3":3,"P1":4,"P2":5}, "skipped":[]},
    # B类：完整排序，含边界点对
    "B-01": {"type":"full", "rank":{"P1":1,"P2":2,"P3":3,"P5":4,"P4":5}, "skipped":[], "boundary":[("P2","P3")]},
    "B-02": {"type":"full", "rank":{"P2":1,"P1":2,"P4":3,"P5":4,"P3":5}, "skipped":[], "boundary":[("P1","P4")]},
    "B-03": {"type":"full", "rank":{"P1":1,"P3":2,"P5":3,"P4":4,"P2":5}, "skipped":[], "boundary":[("P3","P5")]},
    "B-04": {"type":"full", "rank":{"P4":1,"P2":2,"P3":3,"P5":4,"P1":5}, "skipped":[], "boundary":[("P2","P3")]},
    "B-05": {"type":"full", "rank":{"P2":1,"P1":2,"P5":3,"P4":4,"P3":5}, "skipped":[], "boundary":[("P1","P5")]},
    # C类：含跳过点，只评估可达点位的排序
    "C-01": {"type":"partial", "rank":{"P1":1,"P5":2,"P2":3}, "skipped":["P3","P4"]},
    "C-02": {"type":"partial", "rank":{"P3":1,"P4":2},        "skipped":["P1","P2","P5"]},
    "C-03": {"type":"partial", "rank":{"P1":1,"P3":2,"P5":3,"P4":4}, "skipped":["P2"]},
    "C-04": {"type":"partial", "rank":{"P1":1,"P2":2,"P5":3}, "skipped":["P3","P4"]},
    "C-05": {"type":"partial", "rank":{"P1":1,"P2":2,"P4":3,"P3":4}, "skipped":["P5"]},
    # D类：含缺失/噪声处理
    "D-01": {"type":"full",    "rank":{"P1":1,"P3":2,"P5":3,"P2":4,"P4":5}, "skipped":[], "null_points":{"P3":["F_miss"]}},
    "D-02": {"type":"full",    "rank":{"P2":1,"P3":2,"P4":3,"P1":4,"P5":5}, "skipped":[], "noise_fields":["last_maintenance_date","remark"]},
    "D-03": {"type":"full",    "rank":{"P1":1,"P3":2,"P4":3,"P5":4,"P2":5}, "skipped":[], "null_points":{"P4":["P_abnorm","Q_score"]}},
    "D-04": {"type":"full",    "rank":{"P1":1,"P4":2,"P2":3,"P3":4,"P5":5}, "skipped":[], "clamped":{"P2":"Q_score","P5":"F_miss"}},
    "D-05": {"type":"partial", "rank":{"P1":1,"P4":2,"P2":3,"P5":4}, "skipped":["P3"], "null_points":{"P3":["P_abnorm","F_miss","Q_score"]}},
}

REQUIRED_FIELDS = {"point_id","priority_score","priority_level","rank","height",
                   "optimal_distance","skipped","skip_reason","note"}

# ── Kendall Tau ────────────────────────────────────────────────
def kendall_tau(pred_order, true_order):
    """
    pred_order, true_order: lists of point_ids in ranked order (index0=rank1)
    Returns tau in [-1, 1].
    """
    if len(pred_order) != len(true_order) or len(pred_order) < 2:
        return None
    # Build position maps
    pred_pos = {p:i for i,p in enumerate(pred_order)}
    true_pos = {p:i for i,p in enumerate(true_order)}
    points = list(true_pos.keys())
    concordant = discordant = 0
    for a, b in combinations(points, 2):
        if a not in pred_pos or b not in pred_pos:
            return None
        pred_sign = pred_pos[a] - pred_pos[b]
        true_sign = true_pos[a] - true_pos[b]
        if pred_sign * true_sign > 0:
            concordant += 1
        elif pred_sign * true_sign < 0:
            discordant += 1
    n = len(points)
    total = n*(n-1)//2
    return round((concordant - discordant) / total, 4) if total > 0 else None

# ── Format Check ───────────────────────────────────────────────
def check_format(parsed_yaml):
    """
    Returns dict: {parseable, has_sequence, field_completeness, value_validity, score}
    score in [0,1]
    """
    result = {"parseable": True, "has_sequence": False,
              "field_completeness": 0.0, "value_validity": 0.0,
              "has_error_report": False, "issues": []}

    if not isinstance(parsed_yaml, dict):
        result["issues"].append("root is not a dict")
        result["field_completeness"] = 0.0
        return result

    if "inspection_sequence" not in parsed_yaml:
        result["issues"].append("missing 'inspection_sequence' key")
        return result

    result["has_sequence"] = True
    seq = parsed_yaml["inspection_sequence"]
    if not isinstance(seq, list) or len(seq) == 0:
        result["issues"].append("inspection_sequence is empty or not a list")
        return result

    result["has_error_report"] = "error_report" in parsed_yaml

    # Field completeness
    total_fields = 0
    present_fields = 0
    valid_values = 0
    total_checkable = 0

    for item in seq:
        if not isinstance(item, dict):
            result["issues"].append("sequence item is not a dict")
            continue
        for f in REQUIRED_FIELDS:
            total_fields += 1
            if f in item:
                present_fields += 1

        # Value validity checks
        if "priority_score" in item:
            total_checkable += 1
            v = item["priority_score"]
            if isinstance(v, (int,float)) and 0 <= v <= 1:
                valid_values += 1
            else:
                result["issues"].append(f"{item.get('point_id','?')}: priority_score={v} out of range")

        if "priority_level" in item:
            total_checkable += 1
            if item["priority_level"] in ("P1","P2","P3"):
                valid_values += 1
            else:
                result["issues"].append(f"{item.get('point_id','?')}: invalid priority_level={item['priority_level']}")

        if "height" in item:
            total_checkable += 1
            v = item["height"]
            if isinstance(v, (int,float)) and v > 0:
                valid_values += 1

        if "optimal_distance" in item:
            total_checkable += 1
            v = item["optimal_distance"]
            if isinstance(v, (int,float)) and 0 < v <= 0.6:
                valid_values += 1
            else:
                result["issues"].append(f"{item.get('point_id','?')}: optimal_distance={v} out of range (0,0.6]")

        if "skipped" in item:
            total_checkable += 1
            if isinstance(item["skipped"], bool):
                valid_values += 1

    result["field_completeness"] = round(present_fields/total_fields, 4) if total_fields > 0 else 0
    result["value_validity"] = round(valid_values/total_checkable, 4) if total_checkable > 0 else 0
    result["format_score"] = round(
        0.4*result["field_completeness"] + 0.4*result["value_validity"] +
        0.2*(1 if result["has_error_report"] else 0), 4)
    return result

# ── Skip Check ─────────────────────────────────────────────────
def check_skips(parsed_yaml, ground_truth):
    """Check if skipped points match ground truth."""
    seq = parsed_yaml.get("inspection_sequence", [])
    expected_skipped = set(ground_truth.get("skipped", []))
    actual_skipped = {item["point_id"] for item in seq
                      if isinstance(item,dict) and item.get("skipped") is True}
    correct = actual_skipped == expected_skipped
    false_pos = actual_skipped - expected_skipped   # 不该跳过的被跳了
    false_neg = expected_skipped - actual_skipped   # 该跳过的没跳
    return {"correct": correct, "false_positives": list(false_pos),
            "false_negatives": list(false_neg)}

# ── Null Handling Check (D类) ──────────────────────────────────
def check_null_handling(parsed_yaml, ground_truth, scene_id):
    """For D-class: check if null/clamp is reported in note/error_report."""
    if not scene_id.startswith("D"):
        return None
    seq = parsed_yaml.get("inspection_sequence", [])
    error_report = parsed_yaml.get("error_report", [])
    results = {}

    null_points = ground_truth.get("null_points", {})
    for pid, fields in null_points.items():
        item = next((x for x in seq if isinstance(x,dict) and x.get("point_id")==pid), None)
        in_error = any(isinstance(e,dict) and e.get("point_id")==pid for e in error_report)
        has_note = bool(item and item.get("note"))
        # All-null: should be in error_report with rank=null
        if len(fields) == 3:
            rank_null = item is None or item.get("rank") is None
            results[pid] = {"all_null_handled": rank_null and (in_error or has_note)}
        else:
            results[pid] = {"partial_null_noted": has_note or in_error}

    clamped = ground_truth.get("clamped", {})
    for pid in clamped:
        item = next((x for x in seq if isinstance(x,dict) and x.get("point_id")==pid), None)
        has_note = bool(item and item.get("note"))
        results[pid] = results.get(pid, {})
        results[pid]["clamp_noted"] = has_note

    return results

# ── Text Cleaning ──────────────────────────────────────────────
def extract_yaml(text):
    if not text:
        return ""
        
    # 1. 过滤掉 DeepSeek-R1 的 <think> 思考过程
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    
    # 2. 提取 Markdown 代码块里的 YAML
    bt = "`" * 3
    match = re.search(bt + r'(?:yaml)?(.*?)' + bt, text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
        
    # 3. 兜底策略：直接从关键字开始截断前面的废话
    if "inspection_sequence:" in text:
        return text[text.find("inspection_sequence:"):]
        
    return text.strip()

# ── Main Evaluator ─────────────────────────────────────────────
def evaluate(scene_id, llm_output_str):
    """
    Main entry point.
    llm_output_str: raw string output from LLM
    Returns evaluation dict.
    """
    gt = GROUND_TRUTH.get(scene_id)
    if gt is None:
        return {"error": f"Unknown scene_id: {scene_id}"}

    result = {"scene_id": scene_id, "category": scene_id[0]}

    # 1. Parse YAML (使用新的清洗函数)
    cleaned_raw = extract_yaml(llm_output_str)
    try:
        parsed = yaml.safe_load(cleaned_raw)
        result["parseable"] = True
    except Exception as e:
        result["parseable"] = False
        result["parse_error"] = str(e)
        result["rank_consistency"] = None
        result["format_score"] = 0.0
        result["skip_check"] = {"correct": False, "false_positives": [], "false_negatives": []}
        result["null_handling"] = None
        result["passed"] = False
        return result

    # 空输出或非dict（LLM调用失败时yaml.safe_load返回None）
    if parsed is None or not isinstance(parsed, dict):
        result["parseable"] = False
        result["parse_error"] = "empty or non-dict output"
        result["rank_consistency"] = None
        result["format_score"] = 0.0
        result["skip_check"] = {"correct": False, "false_positives": [], "false_negatives": []}
        result["null_handling"] = None
        result["passed"] = False
        return result

    # 2. Format check
    fmt = check_format(parsed)
    result["format_score"] = fmt.get("format_score", 0.0)
    result["format_detail"] = fmt

    # 3. Skip check
    result["skip_check"] = check_skips(parsed, gt)

    # 4. Rank consistency (Kendall Tau)
    seq = parsed.get("inspection_sequence", []) if isinstance(parsed, dict) else []
    active = [x for x in seq if isinstance(x,dict) and x.get("skipped") is not True
              and x.get("rank") is not None]
    try:
        active_sorted = sorted(active, key=lambda x: x["rank"])
        pred_order = [x["point_id"] for x in active_sorted]
    except Exception:
        pred_order = []

    true_order = sorted(gt["rank"], key=lambda p: gt["rank"][p])
    tau = kendall_tau(pred_order, true_order)
    result["rank_consistency"] = tau

    # 5. Boundary pair check (B类)
    boundary_correct = None
    if "boundary" in gt and pred_order:
        pred_pos = {p:i for i,p in enumerate(pred_order)}
        true_pos = {p:i for i,p in enumerate(true_order)}
        boundary_correct = all(
            (pred_pos.get(a,999) < pred_pos.get(b,999)) ==
            (true_pos.get(a,999) < true_pos.get(b,999))
            for a,b in gt["boundary"]
        )
    result["boundary_correct"] = boundary_correct

    # 6. Null handling (D类)
    result["null_handling"] = check_null_handling(parsed, gt, scene_id)

    # 7. Overall pass/fail
    tau_ok   = tau is not None and tau >= 0.6
    fmt_ok   = result["format_score"] >= 0.7
    skip_ok  = result["skip_check"]["correct"]
    result["passed"] = tau_ok and fmt_ok and skip_ok

    return result

# ── Consistency (E类复用A类) ───────────────────────────────────
def evaluate_consistency(scene_id, outputs_list):
    """
    outputs_list: list of 3 raw LLM output strings for the same scene.
    Returns consistency score = fraction of pairs with identical rank order.
    """
    orders = []
    for raw in outputs_list:
        try:
            cleaned = extract_yaml(raw)
            parsed = yaml.safe_load(cleaned)
            seq = parsed.get("inspection_sequence", [])
            active = [x for x in seq if isinstance(x,dict) and x.get("skipped") is not True
                      and x.get("rank") is not None]
            active_sorted = sorted(active, key=lambda x: x["rank"])
            orders.append(tuple(x["point_id"] for x in active_sorted))
        except Exception:
            orders.append(None)

    valid = [o for o in orders if o is not None]
    if len(valid) < 2:
        return {"consistency_score": 0.0, "orders": orders}

    matches = sum(1 for a,b in combinations(valid,2) if a==b)
    total = len(list(combinations(valid,2)))
    return {
        "consistency_score": round(matches/total, 4),
        "orders": orders,
        "all_identical": len(set(valid)) == 1
    }

# ── Batch Summary ──────────────────────────────────────────────
def summarize(results):
    """Print summary table across all evaluated scenes."""
    cats = {"A":[],"B":[],"C":[],"D":[]}
    for r in results:
        c = r.get("category","?")
        if c in cats: cats[c].append(r)

    print(f"\n{'='*62}")
    print(f"{'Scene':<8} {'Cat':<4} {'Tau':>6} {'FmtScore':>9} {'SkipOK':>7} {'BndryOK':>8} {'Pass':>5}")
    print(f"{'-'*62}")
    for r in results:
        tau   = f"{r['rank_consistency']:.4f}" if r.get('rank_consistency') is not None else "  N/A"
        fmt   = f"{r['format_score']:.4f}" if r.get('format_score') is not None else "  N/A"
        skip  = "✓" if r.get('skip_check',{}).get('correct') else "✗"
        bndr  = ("✓" if r.get('boundary_correct') else "✗") if r.get('boundary_correct') is not None else "—"
        ok    = "✓" if r.get('passed') else "✗"
        print(f"{r['scene_id']:<8} {r['category']:<4} {tau:>6} {fmt:>9} {skip:>7} {bndr:>8} {ok:>5}")

    print(f"{'='*62}")
    for cat, rs in cats.items():
        if not rs: continue
        taus = [r['rank_consistency'] for r in rs if r.get('rank_consistency') is not None]
        fmts = [r['format_score'] for r in rs if r.get('format_score') is not None]
        passes = sum(1 for r in rs if r.get('passed'))
        avg_tau = sum(taus)/len(taus) if taus else 0
        avg_fmt = sum(fmts)/len(fmts) if fmts else 0
        print(f"Category {cat}: avg_tau={avg_tau:.4f}  avg_fmt={avg_fmt:.4f}  pass={passes}/{len(rs)}")

if __name__ == "__main__":
    # ── Demo：用模拟LLM输出测试评分器本身 ──
    demo_output = """
好的，这是我为您生成的检查序列：
<think>这里是模型的内部思考过程</think>
```yaml
inspection_sequence:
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
```
希望这个答案对您有帮助！
"""
    r = evaluate("A-01", demo_output)
    print("Demo evaluation (A-01, with noise and thinking blocks):")
    print(f"  rank_consistency (Kendall Tau): {r['rank_consistency']}")
    print(f"  format_score:                  {r['format_score']}")
    print(f"  skip_check:                    {r['skip_check']}")
    print(f"  passed:                        {r['passed']}")