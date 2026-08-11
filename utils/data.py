"""RUN 数据管线的 Jittor 实现（与原版 util/data_val.py 对齐）
增强用 PIL/numpy/cv2（框架无关，与原版一致）；transform 用 numpy 实现；
数据集基于 jt.dataset.Dataset。"""
import os
import random
import numpy as np
from PIL import Image, ImageEnhance
import cv2
import jittor as jt

# ---------------- 数据增强（与原版 util/data_val.py 逐行一致） ----------------

def cv_random_flip(img, label, edge):
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
        edge = edge.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label, edge


def randomCrop(image, label, edge):
    border = 30
    image_width = image.size[0]
    image_height = image.size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1, (image_height - crop_win_height) >> 1,
        (image_width + crop_win_width) >> 1, (image_height + crop_win_height) >> 1)
    return image.crop(random_region), label.crop(random_region), edge.crop(random_region)


def randomRotation(image, label, edge):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        image = image.rotate(random_angle, mode)
        label = label.rotate(random_angle, mode)
        edge = edge.rotate(random_angle, mode)
    return image, label, edge


def colorEnhance(image):
    bright_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    contrast_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    color_intensity = random.randint(0, 20) / 10.0
    image = ImageEnhance.Color(image).enhance(color_intensity)
    sharp_intensity = random.randint(0, 30) / 10.0
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


def randomGaussian(image, mean=0.1, sigma=0.35):
    def gaussianNoisy(im, mean=mean, sigma=sigma):
        for _i in range(len(im)):
            im[_i] += random.gauss(mean, sigma)
        return im

    img = np.asarray(image)
    width, height = img.shape
    img = gaussianNoisy(img[:].flatten(), mean, sigma)
    img = img.reshape([width, height])
    return Image.fromarray(np.uint8(img))


def randomPeper(img):
    img = np.array(img)
    noiseNum = int(0.0015 * img.shape[0] * img.shape[1])
    for i in range(noiseNum):
        randX = random.randint(0, img.shape[0] - 1)
        randY = random.randint(0, img.shape[1] - 1)
        if random.randint(0, 1) == 0:
            img[randX, randY] = 0
        else:
            img[randX, randY] = 255
    return Image.fromarray(img)


# ---------------- transform（numpy 实现，等价于 torchvision 组合） ----------------

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def image_transform(img, size):
    """Resize + ToTensor + Normalize（等价 torchvision）"""
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0  # C,H,W
    arr = (arr - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
    return arr.astype(np.float32)


def mask_transform(mask, size=None):
    """ToTensor（等价 torchvision），可选 resize"""
    if size is not None:
        mask = mask.resize((size, size), Image.BILINEAR)
    arr = np.asarray(mask, dtype=np.float32) / 255.0  # H,W
    return arr[np.newaxis, :, :].astype(np.float32)   # 1,H,W


def threshold_process(a):
    """edge 二值化：>0 置 1（等价原版 Threshold_process）"""
    return np.where(a > 0, 1.0, 0.0).astype(np.float32)


# ---------------- 训练数据集 ----------------

class PolypObjDataset(jt.dataset.Dataset):
    def __init__(self, image_root, gt_root, edge_root, trainsize):
        super().__init__()
        self.trainsize = trainsize
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.edges = [edge_root + f for f in os.listdir(edge_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.edges = sorted(self.edges)
        self.filter_files()
        self.kernel = np.ones((3, 3), np.uint8)
        self.size = len(self.images)

    def __getitem__(self, index):
        image = self.rgb_loader(self.images[index])
        gt = self.binary_loader(self.gts[index])
        edge = cv2.imread(self.edges[index], cv2.IMREAD_GRAYSCALE)
        edge = cv2.dilate(edge, self.kernel, iterations=1)
        edge = Image.fromarray(edge)

        image, gt, edge = cv_random_flip(image, gt, edge)
        image, gt, edge = randomCrop(image, gt, edge)
        image, gt, edge = randomRotation(image, gt, edge)

        image = colorEnhance(image)
        gt = randomPeper(gt)
        edge = randomPeper(edge)

        image = image_transform(image, self.trainsize)
        gt = mask_transform(gt, self.trainsize)
        edge = mask_transform(edge, self.trainsize)
        edge_small = threshold_process(edge)
        return image, gt, edge_small

    def filter_files(self):
        assert len(self.images) == len(self.gts) and len(self.edges) == len(self.images) \
               and len(self.edges) == len(self.gts)
        images, gts, edges = [], [], []
        for img_path, gt_path, edge_path in zip(self.images, self.gts, self.edges):
            img = Image.open(img_path)
            gt = Image.open(gt_path)
            edge = Image.open(edge_path)
            if img.size == gt.size and img.size == edge.size:
                images.append(img_path)
                gts.append(gt_path)
                edges.append(edge_path)
        self.images, self.gts, self.edges = images, gts, edges

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')

    def __len__(self):
        return self.size


def get_loader(image_root, gt_root, edge_root, batchsize, trainsize, shuffle=True, num_workers=0):
    """训练 DataLoader（单卡版；原版为 DDP sampler，先去掉）"""
    dataset = PolypObjDataset(image_root, gt_root, edge_root, trainsize)
    loader = jt.dataset.DataLoader(dataset, batch_size=batchsize, shuffle=shuffle, num_workers=num_workers)
    return loader


# ---------------- 测试数据集 ----------------

class test_dataset(jt.dataset.Dataset):
    def __init__(self, image_root, gt_root, testsize):
        super().__init__()
        self.testsize = testsize
        self.images = [image_root + f for f in os.listdir(image_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.gts = [gt_root + f for f in os.listdir(gt_root) if f.endswith('.jpg') or f.endswith('.png')]
        self.images = sorted(self.images)
        self.gts = sorted(self.gts)
        self.size = len(self.images)

    def __getitem__(self, index):
        image = self.rgb_loader(self.images[index])
        image = image_transform(image, self.testsize)
        gt = self.binary_loader(self.gts[index])
        name = self.images[index].split('/')[-1]
        if name.endswith('.jpg'):
            name = name.split('.jpg')[0] + '.png'
        return image, np.asarray(gt, dtype=np.float32), name

    def rgb_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')

    def binary_loader(self, path):
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('L')

    def __len__(self):
        return self.size


def create_dataloader(image_root, gt_root, testsize):
    """测试 DataLoader（单卡版）"""
    dataset = test_dataset(image_root, gt_root, testsize)
    return jt.dataset.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
