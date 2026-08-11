
# ocr_module.py (PaddleOCR 3.x 兼容 + 参数可调 + 本地模型路径支持)
# - 支持将整个 PP-OCRv5 模型下载到本地后，通过 det_model_dir/rec_model_dir/cls_model_dir 指定路径
# - 可选传入 ocr_version="PP-OCRv5"/"PP-OCRv4"（版本不支持时会自动忽略）
# - 其它阈值/缩放参数保持与之前相同的双命名兼容
from typing import List, Dict, Any, Union
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR

def _poly_to_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]

def _build_ocr(device: str, lang: str, extra_params: Dict[str, Any]):
    base = dict(
        lang=lang,
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )
    # 本地模型与版本号（有则添加到 base）
    for k in ["ocr_version", "det_model_dir", "rec_model_dir", "cls_model_dir", "rec_char_dict_path"]:
        v = extra_params.get(k, None)
        if v is not None:
            base[k] = v

    # 两套命名尝试（检测/识别阈值 + 缩放）
    variant_A = {
        'det_db_thresh': extra_params.get('det_db_thresh'),
        'det_db_box_thresh': extra_params.get('det_db_box_thresh'),
        'det_db_unclip_ratio': extra_params.get('det_db_unclip_ratio'),
        'rec_score_thresh': extra_params.get('rec_score_thresh'),
        'det_limit_type': extra_params.get('det_limit_type'),
        'det_limit_side_len': extra_params.get('det_limit_side_len'),
    }
    variant_A = {k:v for k,v in variant_A.items() if v is not None}

    variant_B = {
        'text_det_db_thresh': extra_params.get('det_db_thresh', extra_params.get('text_det_db_thresh')),
        'text_det_db_box_thresh': extra_params.get('det_db_box_thresh', extra_params.get('text_det_db_box_thresh')),
        'text_det_db_unclip_ratio': extra_params.get('det_db_unclip_ratio', extra_params.get('text_det_db_unclip_ratio')),
        'text_rec_score_thresh': extra_params.get('rec_score_thresh', extra_params.get('text_rec_score_thresh')),
        'text_det_limit_type': extra_params.get('det_limit_type', extra_params.get('text_det_limit_type')),
        'text_det_limit_side_len': extra_params.get('det_limit_side_len', extra_params.get('text_det_limit_side_len')),
    }
    variant_B = {k:v for k,v in variant_B.items() if v is not None}

    try:
        return PaddleOCR(**base, **variant_A)
    except Exception as e_A:
        try:
            return PaddleOCR(**base, **variant_B)
        except Exception as e_B:
            print("[OCRProcessor] Warn: custom OCR params not accepted by PaddleOCR. "
                  "Fallback to defaults. Last errors:",
                  str(e_A)[:120], "|", str(e_B)[:120])
            return PaddleOCR(**base)

class OCRProcessor:
    def __init__(self, use_gpu: bool = True, lang: str = 'en', **ocr_params):
        device = 'gpu:0' if use_gpu else 'cpu'
        self.ocr = _build_ocr(device=device, lang=lang, extra_params=ocr_params)

    def _to_cv_img(self, src: Union[str, bytes, np.ndarray, Image.Image]) -> np.ndarray:
        """Normalize input into a BGR numpy image for PaddleOCR v3 predict()."""
        if isinstance(src, np.ndarray):
            return src
        if isinstance(src, Image.Image):
            return np.array(src.convert("RGB"))[:, :, ::-1]  # PIL RGB -> cv BGR
        if isinstance(src, (bytes, bytearray)):
            arr = np.frombuffer(src, np.uint8)
            import cv2
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Invalid image bytes")
            return img
        if isinstance(src, str):
            # file path
            import cv2
            img = cv2.imread(src, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Cannot read image path: {src}")
            return img
        raise TypeError(f"Unsupported image type: {type(src)}")

    def run_ocr(self, image: Union[str, bytes, np.ndarray, Image.Image]) -> List[Dict[str, Any]]:
        img = self._to_cv_img(image)

        # ---- Preferred path: v3 predict() ----
        results = self.ocr.predict(img) or []
        if results:
            res0 = results[0]
            data = getattr(res0, 'res', None) if hasattr(res0, 'res') else (
                res0 if isinstance(res0, dict) else getattr(res0, '__dict__', None)
            )

            if isinstance(data, dict):
                rec_texts  = data.get('rec_texts')
                rec_scores = data.get('rec_scores')
                rec_boxes  = data.get('rec_boxes')
                dt_polys   = data.get('dt_polys')

                items: List[Dict[str, Any]] = []
                if rec_texts is not None and rec_scores is not None and (rec_boxes is not None or dt_polys is not None):
                    N = len(rec_texts)
                    for i in range(N):
                        text = str(rec_texts[i]) if i < len(rec_texts) else ''
                        try:
                            conf = float(rec_scores[i]) if i < len(rec_scores) else 1.0
                        except Exception:
                            conf = 1.0
                        box = None
                        if rec_boxes is not None and i < len(rec_boxes):
                            x0, y0, x1, y1 = map(int, rec_boxes[i])
                            box = [x0, y0, x1, y1]
                        elif dt_polys is not None and i < len(dt_polys):
                            box = _poly_to_bbox(dt_polys[i])
                        if box is not None:
                            items.append({'text': text, 'confidence': conf, 'box': box})
                    return items

        # ---- Legacy fallback (v2 style). No 'cls' kw in v3. ----
        try:
            legacy = self.ocr.ocr(img)  # no cls=
            if isinstance(legacy, list) and len(legacy) > 0:
                legacy = legacy[0]
            items: List[Dict[str, Any]] = []
            for line in legacy or []:
                coords, (text, conf) = line[0], line[1]
                xs = [pt[0] for pt in coords]; ys = [pt[1] for pt in coords]
                items.append({
                    'text': text,
                    'confidence': float(conf),
                    'box': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
                })
            return items
        except Exception:
            return []
