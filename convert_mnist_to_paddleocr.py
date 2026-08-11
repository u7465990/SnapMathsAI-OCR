import os
from tensorflow.keras.datasets import mnist
from PIL import Image
from PIL import ImageOps
import random

# 读取 MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 创建输出目录
os.makedirs('mnist_data/train', exist_ok=True)
os.makedirs('mnist_data/val',   exist_ok=True)

def save_split(x, y, split, ratio=0.1):
    """split: 'train' or 'val'; ratio: 验证集比例"""
    list_file = open(f'mnist_data/{split}/label.txt', 'w', encoding='utf-8')
    for i, (img, label) in enumerate(zip(x, y)):
        # 随机划分
        if split=='val' and random.random()>ratio: continue
        if split=='train' and random.random()<=ratio: continue

        fname = f'{split}_{i:05d}.png'
        path  = os.path.join('mnist_data', split, fname)
        # 转为灰度图并保存
        img = Image.fromarray(img).convert('L')
        img = ImageOps.invert(img)
        img.save(path)
        # 写入列表：<相对路径><空格><标签>
        list_file.write(f'{path}\t{label}\n')
    list_file.close()

save_split(x_train, y_train, 'train', ratio=0.1)
save_split(x_test,  y_test,  'val',   ratio=1.0)  # 全部作为验证集

import os
from tensorflow.keras.datasets import mnist
from PIL import Image
from PIL import ImageOps
import random

# 读取 MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 创建输出目录
os.makedirs('mnist_data/train', exist_ok=True)
os.makedirs('mnist_data/val',   exist_ok=True)

def save_split(x, y, split, ratio=0.1):
    """split: 'train' or 'val'; ratio: 验证集比例"""
    list_file = open(f'mnist_data/{split}/label.txt', 'w', encoding='utf-8')
    for i, (img, label) in enumerate(zip(x, y)):
        # 随机划分
        if split=='val' and random.random()>ratio: continue
        if split=='train' and random.random()<=ratio: continue

        fname = f'{split}_{i:05d}.png'
        path  = os.path.join('mnist_data', split, fname)
        # 转为灰度图并保存
        img = Image.fromarray(img).convert('L')
        img = ImageOps.invert(img)
        img.save(path)
        # 写入列表：<相对路径><空格><标签>
        list_file.write(f'{path}\t{label}\n')
    list_file.close()

save_split(x_train, y_train, 'train', ratio=0.1)
save_split(x_test,  y_test,  'val',   ratio=1.0)  # 全部作为验证集
