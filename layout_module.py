# layout_module.py
# ============================================================
# 说明：已完全删除对 Hugging Face / LayoutLM / tokenizers 的依赖。
# 这里提供一个“规则 + 简单图像统计”版的布局分类器，以保持项目可运行。
# 规则思路：
#   - question_number：小面积、位于左侧、文本像是题号（如"1", "(2).", "3)"等）
#   - answer：文本主要由数字/四则符号组成，或笔画较“抖/粗糙”（粗糙度高≈手写）
#   - 其余：question_body
# 你可以在下方阈值中微调以适配你的题单版式。
# ============================================================
import re
import cv2
import numpy as np

class LayoutClassifier:
    def __init__(self, *args, **kwargs):
        # 忽略 model_path / num_labels 等参数，保证 infer.py 旧调用兼容
        # 可调阈值：
        self.left_ratio_for_qnum   = 0.32   # 题号通常靠左（图像宽度的 32% 以内）
        self.area_ratio_small_box  = 0.020  # 面积小于整图 2.0% 视作“小块”
        self.answer_area_max_ratio = 0.15   # 答案一般不应过大（>15% 可能是题干）
        self.edge_density_thresh   = 0.020  # 边缘密度阈值（更高≈更像手写）
        self.low_conf_as_answer    = False  # 如果 OCR 置信度低是否更偏向 answer（默认关闭）

        # 标签映射（保持与历史一致，避免可视化出错）
        self.id2label = {0: "question_number", 1: "question_body", 2: "answer"}
        self.label2id = {v: k for k, v in self.id2label.items()}

        # 预编译正则
        self._re_qnum   = re.compile(r"^\(?\s*\d{1,3}\s*\)?[\.)]?$")  # (1) / 2. / 3)
        self._re_digits = re.compile(r"^[\s\-+*/x×÷=\d\.,()\[\]]+$")  # 数字/四则/括号/逗号/点

    # ------------------------ 工具函数 ------------------------
    @staticmethod
    def _clip_box(box, w, h):
        x0, y0, x1, y1 = box
        x0 = max(0, min(int(x0), w-1))
        y0 = max(0, min(int(y0), h-1))
        x1 = max(0, min(int(x1), w-1))
        y1 = max(0, min(int(y1), h-1))
        if x1 <= x0: x1 = min(w-1, x0+1)
        if y1 <= y0: y1 = min(h-1, y0+1)
        return [x0, y0, x1, y1]

    def _edge_density(self, roi):
        """计算 ROI 的边缘密度（Canny 后白色像素比例）。数值大→笔画更抖/复杂→更像手写。"""
        if roi.size == 0:
            return 0.0
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        # 自适应阈值 + Canny，更鲁棒一些
        v = np.median(gray)
        lower = int(max(0, 0.66 * v))
        upper = int(min(255, 1.33 * v))
        edges = cv2.Canny(gray, lower, upper)
        white = float((edges > 0).sum())
        return white / float(edges.size)

    def _is_question_number_like(self, text):
        t = text.strip()
        return bool(self._re_qnum.match(t))

    def _is_digits_or_math(self, text):
        t = text.strip()
        return bool(self._re_digits.match(t))

    # ------------------------ 主逻辑 ------------------------
    def classify_layout(self, ocr_items, image_path):
        img = cv2.imread(image_path)
        if img is None:
            # 读图失败时，全部视作 question_body，避免中断
            return [dict(text=it["text"], box=it["box"], label="question_body") for it in ocr_items]

        H, W = img.shape[:2]
        labeled_items = []

        for it in ocr_items:
            text = it.get("text", "")
            conf = float(it.get("confidence", 1.0))
            box  = self._clip_box(it.get("box", [0,0,1,1]), W, H)

            x0, y0, x1, y1 = box
            bw, bh = max(1, x1-x0), max(1, y1-y0)
            area_ratio = (bw * bh) / float(W * H)
            left_ratio = x0 / float(W)

            # 取 ROI 估计“手写感”
            roi = img[y0:y1, x0:x1]
            e_density = self._edge_density(roi)

            # ----- 规则 1：题号 -----
            if self._is_question_number_like(text) and area_ratio <= self.area_ratio_small_box and left_ratio <= self.left_ratio_for_qnum:
                label = "question_number"
            # ----- 规则 2：答案（数字/算式或“更像手写”） -----
            elif (self._is_digits_or_math(text) and area_ratio <= self.answer_area_max_ratio) or (e_density >= self.edge_density_thresh):
                label = "answer"
            # ----- 规则 3：其余视作题干 -----
            else:
                label = "question_body"

            # 可选：低置信度时更偏向 answer（部分手写被识别不稳）
            if self.low_conf_as_answer and conf < 0.5 and label == "question_body" and self._is_digits_or_math(text):
                label = "answer"

            labeled_items.append({
                "text": text,
                "box":  box,
                "label": label
            })
        return labeled_items
