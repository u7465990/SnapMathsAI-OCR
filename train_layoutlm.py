# -*- coding: utf-8 -*-
"""
训练 LayoutLMv3 进行版面结构分类的脚本
兼容 Label Studio 导出和自定义 JSON 标注。
"""
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification, AdamW, get_linear_schedule_with_warmup
import cv2
from tqdm import tqdm

############################################
#           Collate — 动态 padding          #
############################################

def collate_fn(batch):
    """将同一 batch 中不同长度序列进行 padding。保持全部张量在 CPU，
    在训练循环中再统一移动到 device。"""
    pixel_values = torch.stack([b['pixel_values'] for b in batch])
    input_ids      = [b['input_ids']      for b in batch]
    attention_mask = [b['attention_mask'] for b in batch]
    bbox           = [b['bbox']           for b in batch]
    labels         = [b['labels']         for b in batch]

    max_len = max(x.size(0) for x in input_ids)

    def pad_tensor(t, pad_len, pad_val=0):
        if t.size(0) == pad_len:
            return t
        pad_shape = (pad_len - t.size(0),) + t.shape[1:]
        return torch.cat([t, torch.full(pad_shape, pad_val, dtype=t.dtype)], dim=0)

    padded_input_ids      = torch.stack([pad_tensor(t, max_len, 0)   for t in input_ids])
    padded_attention_mask = torch.stack([pad_tensor(t, max_len, 0)   for t in attention_mask])
    padded_bbox           = torch.stack([pad_tensor(t, max_len, 0)   for t in bbox])
    padded_labels         = torch.stack([pad_tensor(t, max_len, -100) for t in labels])

    return {
        'pixel_values': pixel_values,
        'input_ids': padded_input_ids,
        'attention_mask': padded_attention_mask,
        'bbox': padded_bbox,
        'labels': padded_labels,
    }

############################################
#                 Dataset                  #
############################################

class LayoutLMDataset(Dataset):
    def __init__(self, img_dir, ann_dir, processor, label2id):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.processor = processor
        self.label2id = label2id
        self.files = [f for f in os.listdir(img_dir)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def _parse_annotation(self, ann):
        """返回 words, boxes, labels 列表"""
        results = []
        if isinstance(ann, list):  # Label Studio
            if ann and ann[0].get('annotations'):
                results = ann[0]['annotations'][0].get('result', [])
        else:  # 自定义 JSON
            for item in ann.get('items', []):
                x0, y0, x1, y1 = item['box']
                rid = item.get('id', item['text'])
                results.extend([
                    {'id': rid, 'type': 'rectangle', 'value': {'x': x0/10, 'y': y0/10,
                                                               'width': (x1-x0)/10, 'height': (y1-y0)/10}},
                    {'id': rid, 'type': 'labels',    'value': {'labels': [item['label']]}},
                    {'id': rid, 'type': 'textarea',  'value': {'text':   [item['text']]}}
                ])

        allowed = {'rectangle', 'rectanglelabels', 'labels', 'textarea'}
        grouped = {}
        for r in results:
            if 'id' not in r or r.get('type') not in allowed:
                continue
            grouped.setdefault(r['id'], []).append(r)

        words, boxes, labels = [], [], []
        for items in grouped.values():
            box_item   = next((it for it in items if it['type'] in ('rectangle', 'rectanglelabels')), None)
            text_item  = next((it for it in items if it['type'] == 'textarea'), None)
            label_item = next((it for it in items if it['type'] in ('labels', 'rectanglelabels')), None)
            if not (box_item and text_item):
                continue
            v = box_item['value']
            x0 = int(v['x']*10); y0 = int(v['y']*10)
            x1 = int((v['x']+v['width'] )*10)
            y1 = int((v['y']+v['height'])*10)
            words.append(text_item['value']['text'][0])
            boxes.append([x0, y0, x1, y1])
            lab = label_item['value'].get('labels', ['body'])[0] if label_item else 'body'
            labels.append(self.label2id.get(lab, self.label2id['body']))
        return words, boxes, labels

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        ann_path = os.path.join(self.ann_dir, os.path.splitext(img_name)[0] + '.json')

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with open(ann_path, 'r', encoding='utf-8') as f:
            ann = json.load(f)
        words, boxes, labels = self._parse_annotation(ann)

        enc = self.processor(image, words, boxes=boxes, word_labels=labels,
                             return_tensors='pt', truncation=True, max_length=512)
        return {k: v.squeeze(0) for k, v in enc.items()}

############################################
#               Train 函数                #
############################################

def train():
    img_dir, ann_dir = 'data/pages', 'data/annotations'
    label2id = {'question': 0, 'body': 1, 'answer': 2, 'others':3}
    id2label = {v: k for k, v in label2id.items()}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = LayoutLMv3Processor.from_pretrained('microsoft/layoutlmv3-base', apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        'microsoft/layoutlmv3-base', num_labels=len(label2id),
        id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True).to(device)

    dataset = LayoutLMDataset(img_dir, ann_dir, processor, label2id)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    optimizer  = AdamW(model.parameters(), lr=5e-5)
    total_steps = len(loader) * 3
    scheduler  = get_linear_schedule_with_warmup(optimizer, int(0.1*total_steps), total_steps)

    model.train()
    for epoch in range(1, 4):
        print(f"===== Epoch {epoch}/3 =====")
        total_loss = 0.0
        for batch in tqdm(loader, desc='Training'):
            # 移动到 device
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step(); scheduler.step()
            total_loss += loss.item()
        print(f"Average loss: {total_loss/len(loader):.4f}")

    save_dir = 'models/layoutlm_finetuned'
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir); processor.save_pretrained(save_dir)
    print(f"Model saved to {save_dir}")


if __name__ == '__main__':
    train()

# -*- coding: utf-8 -*-
"""
训练 LayoutLMv3 进行版面结构分类的脚本
兼容 Label Studio 导出和自定义 JSON 标注。
"""
import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import LayoutLMv3Processor, LayoutLMv3ForTokenClassification, AdamW, get_linear_schedule_with_warmup
import cv2
from tqdm import tqdm

############################################
#           Collate — 动态 padding          #
############################################

def collate_fn(batch):
    """将同一 batch 中不同长度序列进行 padding。保持全部张量在 CPU，
    在训练循环中再统一移动到 device。"""
    pixel_values = torch.stack([b['pixel_values'] for b in batch])
    input_ids      = [b['input_ids']      for b in batch]
    attention_mask = [b['attention_mask'] for b in batch]
    bbox           = [b['bbox']           for b in batch]
    labels         = [b['labels']         for b in batch]

    max_len = max(x.size(0) for x in input_ids)

    def pad_tensor(t, pad_len, pad_val=0):
        if t.size(0) == pad_len:
            return t
        pad_shape = (pad_len - t.size(0),) + t.shape[1:]
        return torch.cat([t, torch.full(pad_shape, pad_val, dtype=t.dtype)], dim=0)

    padded_input_ids      = torch.stack([pad_tensor(t, max_len, 0)   for t in input_ids])
    padded_attention_mask = torch.stack([pad_tensor(t, max_len, 0)   for t in attention_mask])
    padded_bbox           = torch.stack([pad_tensor(t, max_len, 0)   for t in bbox])
    padded_labels         = torch.stack([pad_tensor(t, max_len, -100) for t in labels])

    return {
        'pixel_values': pixel_values,
        'input_ids': padded_input_ids,
        'attention_mask': padded_attention_mask,
        'bbox': padded_bbox,
        'labels': padded_labels,
    }

############################################
#                 Dataset                  #
############################################

class LayoutLMDataset(Dataset):
    def __init__(self, img_dir, ann_dir, processor, label2id):
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.processor = processor
        self.label2id = label2id
        self.files = [f for f in os.listdir(img_dir)
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def _parse_annotation(self, ann):
        """返回 words, boxes, labels 列表"""
        results = []
        if isinstance(ann, list):  # Label Studio
            if ann and ann[0].get('annotations'):
                results = ann[0]['annotations'][0].get('result', [])
        else:  # 自定义 JSON
            for item in ann.get('items', []):
                x0, y0, x1, y1 = item['box']
                rid = item.get('id', item['text'])
                results.extend([
                    {'id': rid, 'type': 'rectangle', 'value': {'x': x0/10, 'y': y0/10,
                                                               'width': (x1-x0)/10, 'height': (y1-y0)/10}},
                    {'id': rid, 'type': 'labels',    'value': {'labels': [item['label']]}},
                    {'id': rid, 'type': 'textarea',  'value': {'text':   [item['text']]}}
                ])

        allowed = {'rectangle', 'rectanglelabels', 'labels', 'textarea'}
        grouped = {}
        for r in results:
            if 'id' not in r or r.get('type') not in allowed:
                continue
            grouped.setdefault(r['id'], []).append(r)

        words, boxes, labels = [], [], []
        for items in grouped.values():
            box_item   = next((it for it in items if it['type'] in ('rectangle', 'rectanglelabels')), None)
            text_item  = next((it for it in items if it['type'] == 'textarea'), None)
            label_item = next((it for it in items if it['type'] in ('labels', 'rectanglelabels')), None)
            if not (box_item and text_item):
                continue
            v = box_item['value']
            x0 = int(v['x']*10); y0 = int(v['y']*10)
            x1 = int((v['x']+v['width'] )*10)
            y1 = int((v['y']+v['height'])*10)
            words.append(text_item['value']['text'][0])
            boxes.append([x0, y0, x1, y1])
            lab = label_item['value'].get('labels', ['body'])[0] if label_item else 'body'
            labels.append(self.label2id.get(lab, self.label2id['body']))
        return words, boxes, labels

    def __getitem__(self, idx):
        img_name = self.files[idx]
        img_path = os.path.join(self.img_dir, img_name)
        ann_path = os.path.join(self.ann_dir, os.path.splitext(img_name)[0] + '.json')

        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        with open(ann_path, 'r', encoding='utf-8') as f:
            ann = json.load(f)
        words, boxes, labels = self._parse_annotation(ann)

        enc = self.processor(image, words, boxes=boxes, word_labels=labels,
                             return_tensors='pt', truncation=True, max_length=512)
        return {k: v.squeeze(0) for k, v in enc.items()}

############################################
#               Train 函数                #
############################################

def train():
    img_dir, ann_dir = 'data/pages', 'data/annotations'
    label2id = {'question': 0, 'body': 1, 'answer': 2, 'others':3}
    id2label = {v: k for k, v in label2id.items()}

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    processor = LayoutLMv3Processor.from_pretrained('microsoft/layoutlmv3-base', apply_ocr=False)
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        'microsoft/layoutlmv3-base', num_labels=len(label2id),
        id2label=id2label, label2id=label2id, ignore_mismatched_sizes=True).to(device)

    dataset = LayoutLMDataset(img_dir, ann_dir, processor, label2id)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)

    optimizer  = AdamW(model.parameters(), lr=5e-5)
    total_steps = len(loader) * 3
    scheduler  = get_linear_schedule_with_warmup(optimizer, int(0.1*total_steps), total_steps)

    model.train()
    for epoch in range(1, 4):
        print(f"===== Epoch {epoch}/3 =====")
        total_loss = 0.0
        for batch in tqdm(loader, desc='Training'):
            # 移动到 device
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step(); scheduler.step()
            total_loss += loss.item()
        print(f"Average loss: {total_loss/len(loader):.4f}")

    save_dir = 'models/layoutlm_finetuned'
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir); processor.save_pretrained(save_dir)
    print(f"Model saved to {save_dir}")


if __name__ == '__main__':
    train()
