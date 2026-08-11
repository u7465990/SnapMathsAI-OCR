# -*- coding: utf-8 -*-
# postprocess_vertical_kumon_qna_singlebox.py (with scoring)
# 竖式（加/减）专用后处理：把三行数字聚为一题 → 单题单框，并在 JSON 中直接给出判题结果。

import json, re, argparse
from typing import List, Dict, Tuple

# ---------- 可调参数 ----------
CONF_TH = 0.20        # 置信度阈值
MAX_DIGITS = 4        # 认为是“数字”的最大位数
X_ALIGN_CTR = 0.45    # 水平中心对齐阈值
X_OVERLAP_MIN = 0.40  # 水平重叠阈值
DY_MIN_FACTOR = 0.60  # 相邻行垂直间距下限（相对平均行高）
DY_MAX_FACTOR = 4.50  # 相邻行垂直间距上限
WIDTH_SIM_RATIO = 1.8 # 宽度相似阈值
REQUIRE_TRIPLE = True # 是否必须凑齐3行才算一题

NUM_TOKEN = re.compile(r"^\s*-?\d{1,%d}\s*$" % MAX_DIGITS)

# ---------- 基础工具 ----------
def read_items(in_path: str) -> List[Dict]:
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "items" in data:
        data = data["items"]
    items = []
    for it in data:
        if not isinstance(it, dict):
            continue
        if "box" not in it or not isinstance(it["box"], list) or len(it["box"]) != 4:
            continue
        conf = float(it.get("confidence", 1.0))
        if conf < CONF_TH:
            continue
        text = str(it.get("text", "")).strip()
        items.append({"text": text, "box": [int(v) for v in it["box"]], "conf": conf})
    return items

def cx(box): return 0.5 * (box[0] + box[2])
def cy(box): return 0.5 * (box[1] + box[3])
def w(box):  return max(1, box[2] - box[0])
def h(box):  return max(1, box[3] - box[1])

def overlap_1d(a0, a1, b0, b1) -> float:
    inter = max(0, min(a1, b1) - max(a0, b0))
    wa = max(1, a1 - a0); wb = max(1, b1 - b0)
    return inter / float(min(wa, wb))

def horiz_aligned(b1, b2) -> bool:
    c_aligned = abs(cx(b1) - cx(b2)) <= X_ALIGN_CTR * max(w(b1), w(b2))
    o_aligned = overlap_1d(b1[0], b1[2], b2[0], b2[2]) >= X_OVERLAP_MIN
    return c_aligned or o_aligned

def bbox_union(boxes: List[List[int]]) -> List[int]:
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    return [int(x0), int(y0), int(x1), int(y1)]

def width_similar(b1, b2) -> bool:
    r = max(w(b1), w(b2)) / float(min(w(b1), w(b2)))
    return r <= WIDTH_SIM_RATIO

def digits_only(s: str) -> str:
    s = s.strip()
    neg = s.startswith("-")
    if neg: s = s[1:]
    d = "".join(ch for ch in s if ch.isdigit())
    return "-" + d if neg else d

# ---------- 竖式三行聚合 ----------
def build_vertical_triplets(num_toks: List[Dict]) -> List[List[Dict]]:
    num_toks = sorted(num_toks, key=lambda t: (t["box"][1], t["box"][0]))
    used = set()
    triplets = []
    for i, t1 in enumerate(num_toks):
        if i in used:
            continue
        b1 = t1["box"]; h1 = h(b1)

        # 第二行候选
        cand2 = []
        for j in range(i+1, len(num_toks)):
            if j in used:
                continue
            t2 = num_toks[j]; b2 = t2["box"]; h2 = h(b2)
            if cy(b2) <= cy(b1):
                continue
            if not horiz_aligned(b1, b2):
                continue
            dy = cy(b2) - cy(b1)
            h_avg = 0.5*(h1+h2)
            if not (DY_MIN_FACTOR*h_avg <= dy <= DY_MAX_FACTOR*h_avg):
                continue
            if not width_similar(b1, b2):
                continue
            cand2.append((j, dy))
        if not cand2:
            continue
        cand2.sort(key=lambda x: x[1])
        j, _ = cand2[0]
        t2 = num_toks[j]; b2 = t2["box"]; h2 = h(b2)

        # 第三行候选
        cand3 = []
        for k in range(j+1, len(num_toks)):
            if k in used:
                continue
            t3 = num_toks[k]; b3 = t3["box"]; h3 = h(b3)
            if cy(b3) <= cy(b2):
                continue
            if not horiz_aligned(b2, b3):
                continue
            dy = cy(b3) - cy(b2)
            h_avg = 0.5*(h2+h3)
            if not (DY_MIN_FACTOR*h_avg <= dy <= DY_MAX_FACTOR*h_avg):
                continue
            if not (width_similar(b2, b3) and width_similar(b1, b3)):
                continue
            cand3.append((k, dy))
        if REQUIRE_TRIPLE and not cand3:
            continue

        group_idx = [i, j] + ([cand3[0][0]] if cand3 else [])
        for g in group_idx: used.add(g)
        triplets.append([num_toks[g] for g in group_idx])
    return triplets

# ---------- 判题 ----------
def to_int_keep_sign(s: str) -> int:
    """将 '005' -> 5, '-003' -> -3"""
    s = s.strip()
    neg = s.startswith("-")
    if neg: s = s[1:]
    s = "".join(ch for ch in s if ch.isdigit())
    if s == "": s = "0"
    v = int(s)
    return v if neg else v

def compute(a: int, op: str, b: int):
    return a + b if op == "+" else a - b if op == "-" else None

# ---------- 主入口 ----------
def process(in_path: str, out_path: str, op_char: str):
    items = read_items(in_path)
    nums = [it for it in items if NUM_TOKEN.fullmatch(it["text"] or "")]
    groups = build_vertical_triplets(nums)

    results = []
    for gid, grp in enumerate(groups, 1):
        grp = sorted(grp, key=lambda t: t["box"][1])
        a, b = grp[0], grp[1]
        c = grp[2] if len(grp) >= 3 else None

        a_txt = digits_only(a["text"])
        b_txt = digits_only(b["text"])
        ans_txt = digits_only(c["text"]) if c else ""

        qa_box = bbox_union([t["box"] for t in grp])

        # 题面文本
        question_text = f"{a_txt} {op_char} {b_txt} ="
        qa_text = (question_text + (" " + ans_txt if ans_txt else "")).strip()

        # 计算与判题
        a_val = to_int_keep_sign(a["text"])
        b_val = to_int_keep_sign(b["text"])
        correct = compute(a_val, op_char, b_val)
        user_norm = to_int_keep_sign(c["text"]) if c else None
        is_correct = (user_norm is not None) and (user_norm == correct)

        results.append({
            "id": gid,
            "question_text": question_text,
            "answer_text": ans_txt,
            "qa_text": qa_text,
            "qa_box": qa_box,
            "operator": op_char,
            "correct_answer": correct,
            "user_answer_norm": user_norm,
            "is_correct": bool(is_correct),
            # 可选保留原始三行文本，便于调试
            "raw_top": a["text"], "raw_mid": b["text"], "raw_bot": (c["text"] if c else None),
        })

    # 排序 & 重编号
    results.sort(key=lambda r: (r["qa_box"][1], r["qa_box"][0]))
    for i, r in enumerate(results, 1):
        r["id"] = i

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[OK] Saved {len(results)} vertical QAs (scored) → {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in",  dest="inp", default="output_result.json", help="infer.py 的 OCR JSON")
    ap.add_argument("--out", dest="out", default="output_qna_singlebox.json", help="输出 JSON（含评分）")
    ap.add_argument("--op",  dest="op",  default="-", help="运算符：'-' 或 '+'")
    args = ap.parse_args()
    process(args.inp, args.out, op_char=args.op)

if __name__ == "__main__":
    main()