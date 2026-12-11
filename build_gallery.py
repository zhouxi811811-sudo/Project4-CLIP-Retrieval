from retrieval import Retrieval
import numpy as np

# 1. 加载模型并计算图库特征
r = Retrieval()

# 2. 创建特征缓存文件夹
cache_dir = r.root / 'cache'
cache_dir.mkdir(exist_ok=True)

# 3. 保存图片特征
np.save(
    cache_dir / 'image_features.npy',
    r.images
)

# 4. 保存文字特征
np.save(
    cache_dir / 'text_features.npy',
    r.texts
)

print('图文特征保存成功')