# SnapMathsAI-OCR

数学作业自动识别与批改引擎 —— 基于 **PaddleOCR (PP-OCRv5)** 的竖式算术题 OCR + 自动判分服务。

> ANU COMP4500 软件工程团队项目产出。输入一张竖式（Kumon 式）算术作业照片，自动识别每一题的算式与答案，逐题判定对错，输出结构化 JSON 并通过 FastAPI 暴露为 REST API。

## 核心能力

| 模块 | 文件 | 说明 |
|------|------|------|
| **OCR 服务** | `ocr_service.py` | FastAPI REST 服务：`POST /ocr` 接收图片 → 返回逐题判分结果 |
| **OCR 引擎封装** | `ocr_module.py` | PaddleOCR v3 (PP-OCRv5) 封装，兼容多套参数命名，支持本地模型路径 |
| **布局理解** | `layout_module.py` | 将文本块分类为 `question_number / question_body / answer`（规则 + 图像统计，无外部模型依赖） |
| **判分后处理** | `postprocess_vertical_kumon_qna_singlebox.py` | 竖排题目解析：将 OCR 出的数字按"上-中-下"组装为 `算式 + 答案` 三元组，判定对错 |
| **训练脚本** | `train_layoutlm.py` | LayoutLMv3 布局分类训练脚本 |
| **合成数据** | `convert_mnist_to_paddleocr.py` / `mnist_for_dec.py` | MNIST → 单字符 OCR 数据集 / 640×640 检测页合成 |

## 架构

```
数学作业照片
      │
      ▼
┌──────────────────┐      ┌──────────────────┐      ┌─────────────────┐
│  OCR 引擎         │ ───► │ 竖排后处理        │ ───► │ 自动判分         │
│  PaddleOCR v5     │      │ 组装 算式+答案 三元组 │      │ 逐题 correct_answer │
└──────────────────┘      └──────────────────┘      │  is_correct      │
                                                    └─────────────────┘
      │
      ▼
 JSON 结果 (questions + answers + correctness)
```

## 快速开始

### 方式一：Docker（推荐）

```bash
docker build -t snapmaths-ocr .
docker run -p 8000:8000 snapmaths-ocr

# 测试
curl -X POST http://localhost:8000/ocr \
  -H "Content-Type: multipart/form-data" \
  -F "image=@math_worksheet.jpg"
```

### 方式二：本地运行

```bash
pip install -r requirements.txt

# CLI 推理（在图片框旁标注识别文本 + 输出 JSON）
python infer.py math_worksheet.jpg

# 启动 FastAPI 服务
python -m uvicorn ocr_service:app --host 0.0.0.0 --port 8000
```

> 首次运行会自动下载 PP-OCRv5 模型权重（需联网一次，约几十 MB）。

## API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/ocr` | POST | 上传图片，返回逐题判分结果（multipart/form-data） |
| `/health` | GET | 健康检查 |
| `/warmup` | POST | 预热模型（可选，用于容器冷启动） |

`POST /ocr` 响应示例：

```json
{
  "time_ms": 432.18,
  "results": [
    {
      "id": 1,
      "question_text": "75 - 28 =",
      "answer_text": "47",
      "operator": "-",
      "correct_answer": 47,
      "user_answer_norm": 47,
      "is_correct": true
    }
  ]
}
```

## 关键设计

- **数字规范化**：全角 → 半角、`×` → `*`，提高识别后判分鲁棒性
- **竖排三元组组装**：`build_vertical_triplets` 依据行对齐、列对齐、间距、宽度相似度把散落的数字拼回"算式 - 答案"
- **防幻觉判分**：置信度低于阈值（`CONF_TH = 0.20`）的识别结果直接丢弃，避免低质量识别导致误判
- **无外部依赖的布局分类**：`layout_module` 用规则 + Canny 边缘密度估计手写感，无需下载 LayoutLM 权重即可运行

## 致谢

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [LayoutLMv3](https://github.com/microsoft/unilm)
- MNIST 数据集
