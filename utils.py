
# utils.py
import cv2, json

# 定义不同类别对应的颜色 (BGR格式)
COLOR_MAP = {
    "question_number": (0, 0, 255),   # 红色
    "question_body":   (0, 255, 0),   # 绿色
    "answer":          (255, 0, 0)    # 蓝色
}

def draw_boxes_on_image(image_path, labeled_items, output_image_path):
    """
    在原图上绘制带标签的矩形框，并保存结果图像。
    期望 labeled_items: [{'box':[x0,y0,x1,y1], 'label': 'answer'|'question_body'|'question_number', 'text': '...'}]
    """
    img = cv2.imread(image_path)
    for item in labeled_items:
        label = item.get("label", "question_body")
        color = COLOR_MAP.get(label, (0, 255, 255))  # 若未知类别则用黄色
        x0, y0, x1, y1 = item["box"]
        # 画矩形框
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness=2)
        # 在框的左上方写标签文字
        cv2.putText(img, label, (x0, max(15, y0-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.imwrite(output_image_path, img)

def draw_boxes_with_text(image_path, ocr_items, output_image_path):
    """
    在原图上绘制矩形框，并在框边写入 OCR 识别出的文本（不做布局分类）。
    期望 ocr_items: [{'box':[x0,y0,x1,y1], 'text':'...', 'confidence':0.0}, ...]
    """
    img = cv2.imread(image_path)
    if img is None:
        return
    for item in ocr_items:
        x0, y0, x1, y1 = item["box"]
        text = str(item.get("text",""))
        color = (255, 0, 0)  # 统一用蓝色框（BGR）
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness=2)
        # 避免文字出界
        ty = y0 - 8 if y0 - 8 > 12 else y0 + 22
        # 仅展示前 24 个字符，过长截断
        disp = text if len(text) <= 24 else (text[:24] + "…")
        cv2.putText(img, disp, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    cv2.imwrite(output_image_path, img)

def save_results_json(labeled_items, output_json_path):
    """
    将识别和分类结果保存为JSON文件。
    """
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(labeled_items, f, ensure_ascii=False, indent=2)
