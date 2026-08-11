import os
import random
import json
from tensorflow.keras.datasets import mnist
from PIL import Image

# ================= 参数设置 =================
NUM_DIGITS = 10            # 每张图中放置的数字个数
IMAGE_SIZE = (640, 640)    # 画布大小 (宽, 高)
VAL_RATIO = 0.1            # 验证集比例
OUTPUT_DIR = 'mnist_data_composite'  # 输出主目录

# ================= 工具函数 =================
def ensure_dir(path):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def generate_composite(images, labels, split_dir, count, label_file):
    """
    生成指定数量的复合图像，并把坐标及标签写入 label_file
    images: numpy.ndarray, 原始 MNIST 图像数组
    labels: numpy.ndarray, 对应的标签数组
    split_dir: str, 图像输出目录
    count: int, 生成图像张数
    label_file: 文件句柄, 写入格式: "文件名\tJSON坐标列表"
    """
    for i in range(count):
        # 创建白底画布（单通道）
        canvas = Image.new('L', IMAGE_SIZE, color=255)
        annos = []
        for _ in range(NUM_DIGITS):
            idx = random.randrange(len(images))
            digit_img = Image.fromarray(images[idx]).resize((28, 28))
            label = str(labels[idx])
            # 随机放置位置
            max_x = IMAGE_SIZE[0] - digit_img.width
            max_y = IMAGE_SIZE[1] - digit_img.height
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
            canvas.paste(digit_img, (x, y))
            # 记录四点坐标
            points = [
                [x, y],
                [x + digit_img.width, y],
                [x + digit_img.width, y + digit_img.height],
                [x, y + digit_img.height],
            ]
            annos.append({
                "points": points,
                "transcription": label
            })
        # 保存图像（转为RGB以保证3通道）
        fname = f"{i:05d}.png"
        out_path = os.path.join(split_dir, fname)
        canvas.convert('RGB').save(out_path)
        # 写入 label.txt，使用 Tab 分隔
        label_file.write(f"{fname}\t{json.dumps(annos, ensure_ascii=False)}\n")


if __name__ == '__main__':
    # 读取 MNIST 数据集
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # 计算生成数量：训练集与验证集分别用完整 train/test 的图像数除以每张包含的数字数
    train_count = len(x_train) // NUM_DIGITS
    val_count = len(x_test) // NUM_DIGITS

    # 创建输出目录及子目录
    train_dir = os.path.join(OUTPUT_DIR, 'train')
    val_dir = os.path.join(OUTPUT_DIR, 'val')
    ensure_dir(train_dir)
    ensure_dir(val_dir)

    # 打开 label.txt
    train_label_f = open(os.path.join(train_dir, 'label.txt'), 'w', encoding='utf-8')
    val_label_f = open(os.path.join(val_dir, 'label.txt'), 'w', encoding='utf-8')

    # 生成复合图像
    generate_composite(x_train, y_train, train_dir, train_count, train_label_f)
    generate_composite(x_test,  y_test,  val_dir,   val_count,   val_label_f)

    # 关闭文件
    train_label_f.close()
    val_label_f.close()

    print("生成完毕：", OUTPUT_DIR)
import os
import random
import json
from tensorflow.keras.datasets import mnist
from PIL import Image

# ================= 参数设置 =================
NUM_DIGITS = 10            # 每张图中放置的数字个数
IMAGE_SIZE = (640, 640)    # 画布大小 (宽, 高)
VAL_RATIO = 0.1            # 验证集比例
OUTPUT_DIR = 'mnist_data_composite'  # 输出主目录

# ================= 工具函数 =================
def ensure_dir(path):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def generate_composite(images, labels, split_dir, count, label_file):
    """
    生成指定数量的复合图像，并把坐标及标签写入 label_file
    images: numpy.ndarray, 原始 MNIST 图像数组
    labels: numpy.ndarray, 对应的标签数组
    split_dir: str, 图像输出目录
    count: int, 生成图像张数
    label_file: 文件句柄, 写入格式: "文件名\tJSON坐标列表"
    """
    for i in range(count):
        # 创建白底画布（单通道）
        canvas = Image.new('L', IMAGE_SIZE, color=255)
        annos = []
        for _ in range(NUM_DIGITS):
            idx = random.randrange(len(images))
            digit_img = Image.fromarray(images[idx]).resize((28, 28))
            label = str(labels[idx])
            # 随机放置位置
            max_x = IMAGE_SIZE[0] - digit_img.width
            max_y = IMAGE_SIZE[1] - digit_img.height
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
            canvas.paste(digit_img, (x, y))
            # 记录四点坐标
            points = [
                [x, y],
                [x + digit_img.width, y],
                [x + digit_img.width, y + digit_img.height],
                [x, y + digit_img.height],
            ]
            annos.append({
                "points": points,
                "transcription": label
            })
        # 保存图像（转为RGB以保证3通道）
        fname = f"{i:05d}.png"
        out_path = os.path.join(split_dir, fname)
        canvas.convert('RGB').save(out_path)
        # 写入 label.txt，使用 Tab 分隔
        label_file.write(f"{fname}\t{json.dumps(annos, ensure_ascii=False)}\n")


if __name__ == '__main__':
    # 读取 MNIST 数据集
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    # 计算生成数量：训练集与验证集分别用完整 train/test 的图像数除以每张包含的数字数
    train_count = len(x_train) // NUM_DIGITS
    val_count = len(x_test) // NUM_DIGITS

    # 创建输出目录及子目录
    train_dir = os.path.join(OUTPUT_DIR, 'train')
    val_dir = os.path.join(OUTPUT_DIR, 'val')
    ensure_dir(train_dir)
    ensure_dir(val_dir)

    # 打开 label.txt
    train_label_f = open(os.path.join(train_dir, 'label.txt'), 'w', encoding='utf-8')
    val_label_f = open(os.path.join(val_dir, 'label.txt'), 'w', encoding='utf-8')

    # 生成复合图像
    generate_composite(x_train, y_train, train_dir, train_count, train_label_f)
    generate_composite(x_test,  y_test,  val_dir,   val_count,   val_label_f)

    # 关闭文件
    train_label_f.close()
    val_label_f.close()

    print("生成完毕：", OUTPUT_DIR)