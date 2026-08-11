# -*- coding: utf-8 -*-
# visualize_qna_boxes.py (score-aware)
# 读取 postprocess 产物（含 is_correct），按正误着色：绿=正确，红=错误；默认不显示序号。

import json, argparse, unicodedata, os
from typing import List, Dict, Optional
from PIL import Image, ImageDraw, ImageFont

GREEN = (0, 200, 0)
RED   = (230, 50, 50)
DEFAULT_COLOR = (0, 255, 0)

def load_results(p: str) -> List[Dict]:
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "items" in data:
        data = data["items"]
    return data

def as_qa_box(item: Dict) -> Optional[List[int]]:
    if item.get("qa_box"):
        return item["qa_box"]
    qb, ab = item.get("question_box"), item.get("answer_box")
    if qb and ab:
        return [min(qb[0], ab[0]), min(qb[1], ab[1]), max(qb[2], ab[2]), max(qb[3], ab[3])]
    return None

def draw_box(draw: ImageDraw.ImageDraw, box: List[int], width: int, color=(0, 255, 0)):
    x0, y0, x1, y1 = box
    for w in range(width):
        draw.rectangle([x0 - w, y0 - w, x1 + w, y1 + w], outline=color)

def normalize_ascii(s: str) -> str:
    repl = {
        "×": "x", "X": "x", "÷": "/", "＝": "=", "：": ":", "，": ",", "．": ".",
        "（": "(", "）": ")", "【": "[", "】": "]", "“": "\"", "”": "\"", "＂": "\"",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKC", s)
    return "".join(ch if ord(ch) < 128 else "?" for ch in s)

def try_load_font(size: int, user_font: Optional[str] = None) -> ImageFont.ImageFont:
    cand = []
    if user_font: cand.append(user_font)
    cand += [
        # macOS
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/Hiragino Sans W3.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode MS.ttf",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        # Windows
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/arialuni.ttf",
        "C:/Windows/Fonts/DejaVuSans.ttf",
        # local
        "DejaVuSans.ttf",
    ]
    for p in cand:
        try:
            if os.path.isfile(p):
                return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()

def draw_text_safe(draw: ImageDraw.ImageDraw, xy, text: str, font, fill, ascii_only=False):
    try:
        draw.text(xy, text if not ascii_only else normalize_ascii(text), fill=fill, font=font)
    except Exception:
        draw.text(xy, normalize_ascii(text), fill=fill, font=font)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img",  required=True, help="原始图片路径")
    ap.add_argument("--json", required=True, help="postprocess 输出 JSON（含 is_correct 更佳）")
    ap.add_argument("--out",  default="annotated_qna.png", help="输出标注图")
    ap.add_argument("--linewidth", type=int, default=5, help="框线宽度")
    #ap.add_argument("--show_text", default="false", action="store_true", help="在框里显示题面/答案")
    ap.add_argument("--font", default="", help="字体文件路径（macOS 推荐 /System/Library/Fonts/PingFang.ttc）")
    ap.add_argument("--fontsize", type=int, default=22, help="字号")
    ap.add_argument("--ascii_only", action="store_true", help="仅用 ASCII 文本绘制")
    args = ap.parse_args()

    im = Image.open(args.img).convert("RGB")
    draw = ImageDraw.Draw(im)
    font = try_load_font(args.fontsize, args.font if args.font else None)

    items = load_results(args.json)
    cnt = 0
    for it in items:
        box = as_qa_box(it)
        if not box:
            continue

        # 颜色：若 JSON 有 is_correct 字段，绿=对、红=错；否则用默认色
        if "is_correct" in it:
            color = GREEN if it["is_correct"] else RED
        else:
            color = DEFAULT_COLOR

        draw_box(draw, box, width=args.linewidth, color=color)

        #if args.show_text:
        #    qa_text = it.get("qa_text") or f"{it.get('question_text','')} {it.get('answer_text','')}"
        #    draw_text_safe(draw, (box[0]+6, box[1]+6), qa_text, font, fill=color, ascii_only=args.ascii_only)

        cnt += 1

    im.save(args.out)
    print(f"[OK] Drew {cnt} boxes → {args.out}")

if __name__ == "__main__":
    main()