# ocr_service.py
import os, io, time, json, re, argparse
from typing import List, Dict, Tuple
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from ocr_module import OCRProcessor
from utils import draw_boxes_with_text, save_results_json
from PIL import Image

app = FastAPI(title="Paddle OCR Service")

ocr_kwargs = dict(
    det_db_thresh=0.32,
    det_db_box_thresh=0.62,
    det_db_unclip_ratio=1.35,
    ocr_version="PP-OCRv5",
)

_processor = OCRProcessor(use_gpu=False, lang='en', **ocr_kwargs)

def normalize_digits(text: str) -> str:
    full = "０１２３４５６７８９"; half = "0123456789"
    for f, h in zip(full, half): text = text.replace(f, h)
    text = text.replace('×', '*')
    return text

SAVE_DIR = os.getenv("SAVE_DIR")  # Optional: set an env var to save results

@app.get("/")
def root():
    return {"ok": True}

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/warmup")
def warmup():
    _processor.run_ocr(None)
    return {"warmed": True}

# ---------- helper to canonicalize box formats ----------
def box_to_bbox(box) -> List[int]:
    """
    Accepts common OCR box formats and returns [x0,y0,x1,y1] (ints).
    - If box is already [x0,y0,x1,y1] returns as ints.
    - If box is polygon [[x1,y1],[x2,y2],...], compute min/max.
    """
    try:
        # already bbox flat 4 numbers
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
            x0, y0, x1, y1 = box
            return [int(x0), int(y0), int(x1), int(y1)]
        # polygon points
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in box):
            xs = [p[0] for p in box]; ys = [p[1] for p in box]
            return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        # flattened mixed (x,y,x,y,...)
        flat = []
        for e in box:
            if isinstance(e, (list, tuple)):
                flat.extend(e)
            else:
                flat.append(e)
        if len(flat) >= 4:
            xs = flat[::2]; ys = flat[1::2]
            return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
    except Exception:
        pass
    # fallback zero box
    return [0,0,0,0]

# ====== postprocess constants & helpers (copied from postprocess_vertical_kumon_qna_singlebox.py) ======
CONF_TH = 0.20
MAX_DIGITS = 4
X_ALIGN_CTR = 0.45
X_OVERLAP_MIN = 0.40
DY_MIN_FACTOR = 0.60
DY_MAX_FACTOR = 4.50
WIDTH_SIM_RATIO = 1.8
REQUIRE_TRIPLE = True
NUM_TOKEN = re.compile(r"^\s*-?\d{1,%d}\s*$" % MAX_DIGITS)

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

def to_int_keep_sign(s: str) -> int:
    """将 '005' -> 5, '-003' -> -3"""
    s = s.strip()
    neg = s.startswith("-")
    if neg: s = s[1:]
    s = "".join(ch for ch in s if ch.isdigit())
    if s == "": s = "0"
    v = int(s)
    return -v if neg else v

def compute(a: int, op: str, b: int):
    return a + b if op == "+" else a - b if op == "-" else None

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

def kumon_postprocess(items: List[Dict], op_char: str = "-") -> List[Dict]:
    # Filter by confidence threshold and valid box; normalize boxes to [x0,y0,x1,y1]
    filtered = []
    for it in items:
        if not isinstance(it, dict): continue
        if "box" not in it: continue
        bbox = box_to_bbox(it["box"])
        conf = float(it.get("confidence", 1.0))
        if conf < CONF_TH: continue
        # defensive normalize text
        text = normalize_digits(str(it.get("text", "") or "")).strip()
        filtered.append({"text": text, "box": bbox, "conf": conf})

    nums = [it for it in filtered if NUM_TOKEN.fullmatch(it["text"] or "")]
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

        question_text = f"{a_txt} {op_char} {b_txt} ="
        qa_text = (question_text + (" " + ans_txt if ans_txt else "")).strip()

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
            "raw_top": a["text"], "raw_mid": b["text"], "raw_bot": (c["text"] if c else None),
        })

    results.sort(key=lambda r: (r["qa_box"][1], r["qa_box"][0]))
    for i, r in enumerate(results, 1):
        r["id"] = i

    return results

@app.post("/ocr")
async def ocr_endpoint(image: UploadFile = File(...)):
    img_bytes = await image.read()
    t0 = time.perf_counter()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    raw_results = _processor.run_ocr(pil_img)
    # normalize digits and ensure text present
    for r in raw_results:
        r["text"] = normalize_digits(str(r.get("text", "")))
    t_ocr_ms = (time.perf_counter() - t0) * 1000.0

    # save raw OCR JSON
    out_raw = os.path.join(SAVE_DIR, "output_result.json") if SAVE_DIR else "output_result.json"
    try:
        os.makedirs(os.path.dirname(out_raw), exist_ok=True) if SAVE_DIR else None
    except Exception:
        pass
    try:
        save_results_json(raw_results, out_raw)
    except Exception:
        with open(out_raw, "w", encoding="utf-8") as f:
            json.dump(raw_results, f, ensure_ascii=False, indent=2)

    # postprocess
    processed_results = kumon_postprocess(raw_results, op_char="-")
    out_qna = os.path.join(SAVE_DIR, "output_qna_singlebox.json") if SAVE_DIR else "output_qna_singlebox.json"
    try:
        with open(out_qna, "w", encoding="utf-8") as f:
            json.dump(processed_results, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    saved = {}
    if SAVE_DIR:
        try:
            ts = int(time.time() * 1000)
            out_img = os.path.join(SAVE_DIR, f"vis_{ts}.jpg")
            draw_boxes_with_text(pil_img, raw_results, out_img)
            saved = {"output_image": out_img, "output_json": out_raw, "output_qna": out_qna}
        except Exception:
            pass

    return {
        "time_ms": round(t_ocr_ms, 2),
        "results": processed_results,
        "saved": saved or {"output_result": out_raw, "output_qna": out_qna}
    }