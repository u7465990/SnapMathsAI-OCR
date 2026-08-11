
# infer.py（无布局分类：在框边输出识别内容；仅在终端打印耗时，不叠加到图像上）
import argparse
import time
from ocr_module import OCRProcessor
from utils import draw_boxes_with_text, save_results_json

class Timer:
    def __init__(self, name=""):
        self.name = name
        self.t0 = None
        self.elapsed = 0.0
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.t0

# ===== 路径参数 =====
parser = argparse.ArgumentParser(description="PaddleOCR 推理：识别图片中的文字并在框旁标注")
parser.add_argument("image", nargs="?", default="sample.png", help="输入图片路径")
parser.add_argument("--out-img", default="output_visualized.jpg", help="标注结果图片输出路径")
parser.add_argument("--out-json", default="output_result.json", help="识别结果 JSON 输出路径")
args = parser.parse_args()

IMAGE_PATH = args.image
OUTPUT_IMG = args.out_img
OUTPUT_JSON = args.out_json

# ===== OCR 参数（与你的UI一一对应，可按需修改） =====
ocr_kwargs = dict(
    det_db_thresh=0.32,
    det_db_box_thresh=0.62,
    det_db_unclip_ratio=1.35,
    # rec_score_thresh=0.00,
    #det_limit_type="short",
    #det_limit_side_len=1024,
    # 下面这些是“本地/版本选择”相关（先留空，见 README 指南）：
    ocr_version="PP-OCRv5",
    # det_model_dir=r"C:\Projects\PP-OCRv5\PP-OCRv5_server_det_infer",
    # rec_model_dir=r"C:\Projects\PP-OCRv5\PP-OCRv5_server_rec_infer",
    # det_model_dir=r"E:\OCR Models\OCR_RNJ\PP-OCRv5\PP-OCRv5_server_det_infer",
    # rec_model_dir=r"E:\OCR Models\OCR_RNJ\PP-OCRv5\PP-OCRv5_server_rec_infer",
    # cls_model_dir=r"C:\Users\User\PycharmProjects\MathSnap\models\ppocrv5\cls",
    # rec_char_dict_path=r"C:\Users\User\PycharmProjects\MathSnap\models\ppocrv5\ppocr_keys_v1.txt",
)

ocr_processor = OCRProcessor(use_gpu=False, lang='en', **ocr_kwargs)

with Timer("OCR") as t_ocr:
    ocr_results = ocr_processor.run_ocr(IMAGE_PATH)


def normalize_digits(text):
    """Convert full-width digits to half-width ASCII"""
    full_width = "０１２３４５６７８９"
    half_width = "0123456789"
    for fw, hw in zip(full_width, half_width):
        text = text.replace(fw, hw)
    text = text.replace('×', '*')
    return text



# After OCR processing
for result in ocr_results:
    result['text'] = normalize_digits(result['text'])
    # result['text'] = result['text'].replace('×', '*')


with Timer("Draw+Save") as t_io:
    # 直接把识别文本写在框旁，不做布局分类
    draw_boxes_with_text(IMAGE_PATH, ocr_results, OUTPUT_IMG)
    save_results_json(ocr_results, OUTPUT_JSON)

total_time = t_ocr.elapsed + t_io.elapsed

print(f"[Time] OCR={t_ocr.elapsed*1000:.1f} ms, Draw+Save={t_io.elapsed*1000:.1f} ms, Total={total_time*1000:.1f} ms")
print("Saved:", OUTPUT_IMG, "and", OUTPUT_JSON)
