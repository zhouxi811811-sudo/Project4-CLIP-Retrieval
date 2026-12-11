import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import json
from pathlib import Path
import numpy as np
from clip import CLIP


class Retrieval:

    def __init__(self):

        # 1. 获取项目根目录
        self.root = Path(__file__).resolve().parent

        # 2. 加载CLIP模型
        self.model = CLIP()

        # 3. 读取图库记录
        with (self.root / 'demo_data/cases.json').open(
            encoding='utf-8'
        ) as f:
            self.gallery = json.load(f)['gallery']

        # 4. 设置图片所在目录
        self.image_root = self.root / 'demo_data'

        # 5. 设置缓存文件路径
        image_cache = self.root / 'cache/image_features.npy'
        text_cache = self.root / 'cache/text_features.npy'

        # 6. 判断缓存是否存在
        if image_cache.exists() and text_cache.exists():

            # 直接读取缓存特征
            self.images = np.load(image_cache)
            self.texts = np.load(text_cache)

            print('已加载图文特征缓存')

        else:

            # 缓存不存在，重新计算图片特征
            self.images = np.concatenate([
                self.model.encode_image(
                    self.image_root / row['image']
                )
                for row in self.gallery
            ])

            # 重新计算文字特征
            self.texts = self.model.encode_text([
                row['text'] for row in self.gallery
            ])

            print('已完成图文特征计算')

    def text_to_image(self, text):

        # 1. 提取查询文字的特征
        query = self.model.encode_text(text)

        # 2. 计算文字与所有图片的相似度
        scores = self.model.similarity(
            self.images, query
        )[:, 0]

        # 3. 返回所有图片的匹配分数
        return scores
    
    def image_to_text(self, image):

        # 1. 提取查询图片的特征
        query = self.model.encode_image(image)

        # 2. 计算图片与所有文字的相似度
        scores = self.model.similarity(
            query, self.texts
        )[0]

        # 3. 返回所有文字的匹配分数
        return scores
    
    def get_results(self, scores, top_k=3):

        # 1. 按相似度从高到低排序
        order = self.model.rank(scores)[:top_k]

        # 2. 保存检索结果
        results = []

        # 3. 遍历排名靠前的记录
        for index in order:
            row = self.gallery[int(index)]

            results.append({
                'index': int(index),
                'score': float(scores[index]),
                'image': str(self.image_root / row['image']),
                'caption': row['caption'],
                'headline': row['headline']
            })

        # 4. 返回检索结果
        return results