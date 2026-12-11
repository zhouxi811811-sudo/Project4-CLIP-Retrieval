
# CLIP Multimodal Retrieval System

## 1. 项目简介 Project Overview

本项目为 Python 程序设计课程 Project 4，
基于 NumPy 实现 CLIP 多模态图文检索模型，
并使用 FastAPI 构建可交互的网页应用。

项目复用 Project 1 中实现的图像编码器，
结合 Project 2 中学习的 Matplotlib 可视化技术，
完成图像与文本之间的双向语义检索。

## 2. 项目功能 Features

- Text-to-Image Retrieval：文字搜图片
- Image-to-Text Retrieval：图片搜文字
- Top 3 检索结果排序与展示
- Matplotlib 相似度分数柱状图
- 图片上传与预览
- 图文特征磁盘缓存
- FastAPI Web 交互界面
- 输入检查与错误提示

## 3. 技术栈 Technology Stack

| 技术 | 用途 |
|---|---|
| Python | 项目开发语言 |
| NumPy | 模型计算与矩阵运算 |
| Pillow | 图像读取与预处理 |
| OpenCLIP | 预训练模型权重 |
| Matplotlib | 检索分数可视化 |
| FastAPI | Web 后端 |
| Uvicorn | Web 服务器 |
| HTML / CSS | 网页结构与样式 |
| JavaScript | 网页交互及 API 调用 |

## 4. 模型原理 Model Architecture

本项目采用 CLIP 双编码器结构，
将图片和文字映射到共同的 512 维特征空间。

### 4.1 Image Encoder

- Image Patchification
- Patch Embedding
- CLS Token
- Positional Embedding
- Multi-Head Attention
- Transformer Blocks
- Feature Projection
- L2 Normalization

图像编码器复用 Project 1 中完成的实现。

### 4.2 Text Encoder

- Token Embedding
- Positional Embedding
- Causal Attention
- 12 Transformer Blocks
- EOT Token Pooling
- Feature Projection
- L2 Normalization

文本编码器使用因果注意力机制，
提取 EOT Token 对应的特征，
并将其映射到共同的特征空间。

### 4.3 Similarity Calculation

图像与文本特征经过 L2 归一化后，
使用矩阵乘法计算余弦相似度：

    scores = image_features @ text_features.T

相似度越高，表示模型认为图文之间的语义匹配程度越高。

相似度分数不代表正确概率或模型准确率。

### 4.4 Contrastive Loss

实现双向 CLIP 对比损失：

    Loss = (Loss_i2t + Loss_t2i) / 2

使用数值稳定的交叉熵计算方法，
避免指数运算中的数值溢出。

## 5. 系统架构 System Architecture

    User Input
        |
        v
    HTML / CSS / JavaScript
        |
        v
    FastAPI
        |
        v
    Retrieval Module
        |
        v
    NumPy CLIP Model
        |
        v
    Similarity Scores
        |
        +----> Top 3 Results
        |
        +----> Matplotlib Chart
        |
        v
    Web Interface

## 6. 项目结构 Project Structure

    project4-multimodal-student/
    |
    |-- app.py
    |-- clip.py
    |-- image_encoder.py
    |-- text_encoder.py
    |-- helpers.py
    |-- preprocess_image.py
    |-- preprocess_text.py
    |-- retrieval.py
    |-- visualization.py
    |-- build_gallery.py
    |-- test.py
    |-- CHECKS.json
    |-- requirements.txt
    |-- README.md
    |-- .gitignore
    |
    |-- templates/
    |   |-- index.html
    |
    |-- demo_data/
    |   |-- images/
    |   |-- cases.json
    |   |-- reference.npz
    |
    |-- openclip.npz
    |
    |-- cache/
    |   |-- image_features.npy
    |   |-- text_features.npy
    |
    |-- charts/

其中 openclip.npz 为课程提供的模型权重，
cache 和 charts 为运行过程中生成的目录。

部分大型文件和自动生成文件不上传至 GitHub。

## 7. 安装与运行 Installation

请先克隆仓库并进入根目录：

    git clone https://github.com/zhouxi811811-sudo/Project4-CLIP-Retrieval.git
    cd Project4-CLIP-Retrieval

### 7.1 创建虚拟环境

    python3 -m venv .venv

macOS / Linux:

    source .venv/bin/activate

Windows PowerShell:

    .venv\Scripts\Activate.ps1

### 7.2 安装依赖

    python -m pip install -r requirements.txt

### 7.3 准备模型权重及课程数据

将老师提供的 openclip.npz 放在项目根目录，
与 clip.py 位于同一级目录。

保留课程学生包中的 demo_data、
参考特征以及其他必要数据文件。

由于模型权重约为 613 MB，
本仓库不直接上传该文件。

### 7.4 运行模型测试

    python -B test.py --check

### 7.5 建立图文特征缓存

    python -B build_gallery.py

程序会生成：

- cache/image_features.npy
- cache/text_features.npy

如果修改图库内容、记录顺序、模型权重或编码器，
请先删除旧缓存，再重新运行 build_gallery.py。

### 7.6 启动网页服务器

    python -m uvicorn app:app --reload

在浏览器中打开：

http://127.0.0.1:8000

API 测试页面：

http://127.0.0.1:8000/docs

## 8. 使用说明 Usage

### 8.1 文字搜图片

1. 在网页输入英文图片描述。
2. 点击搜索图片。
3. 查看匹配度最高的三张图片。
4. 查看对应的相似度分数及柱状图。

### 8.2 图片搜文字

1. 选择并上传一张图片。
2. 查看上传图片预览。
3. 点击搜索文字。
4. 查看匹配度最高的三条文字记录。
5. 查看相似度分数柱状图。

## 9. API 接口

| Method | Endpoint | Description |
|---|---|---|
| GET | / | 网页首页 |
| GET | /search/text | 文字搜图片 |
| POST | /search/image | 图片搜文字 |
| GET | /docs | Swagger API 文档 |

文字检索示例：

    /search/text?query=a%20panda

图片检索使用 multipart/form-data，
上传字段名称为 file。

两个检索接口均返回全部候选记录的相似度分数、
Top 3 检索结果及柱状图地址。

## 10. 实验结果 Experimental Results

模型通过课程提供的参考特征检查，
图像与文本特征均与教师 FP32 参考结果一致。

| 检查项目 | 结果 |
|---|---|
| Image Embedding Check | PASS |
| Text Embedding Check | PASS |
| Symmetric Contrastive Loss | PASS |
| Text-to-Image Retrieval | 5/5 PASS |
| Image-to-Text Retrieval | 5/5 PASS |
| Total Curated Cases | 10/10 PASS |

实际运行得到的双向对比损失：

    1.2921942470711656e-05

当前演示图库包含 10 条图文记录，
图像及文本特征矩阵形状均为：

    (10, 512)

注意：10/10 表示精选测试案例全部通过，
不代表完整数据集的检索准确率为 100%。

## 11. 项目实现与改进

- 复用 Project 1 图像编码器。
- 完成文本编码器的 NumPy 实现。
- 实现图文余弦相似度计算。
- 实现双向 CLIP 对比损失。
- 建立独立的双向检索模块。
- 使用 NumPy 文件缓存图库特征。
- 使用 Matplotlib 展示所有候选分数。
- 基于 FastAPI 构建检索接口。
- 实现支持双向检索的交互式网页。

## 12. 局限性与未来改进

- 当前演示图库规模较小。
- 模型使用 CPU 进行 NumPy 推理。
- 图库缓存需要在数据变化后手动更新。
- 自动生成的柱状图尚未实现定期清理。
- 当前网页主要面向本地课程实验展示。
- 未来可扩充图库并优化检索性能。

## 13. References and Acknowledgements

- Python Project 1: NumPy Image Encoder
- Python Project 2: Data Visualization
- Python Project 4: Multimodal Retrieval
- OpenAI CLIP
- OpenCLIP
- NumPy
- Matplotlib
- FastAPI

预训练模型权重、初始代码及演示数据由课程提供。

## 14. 未随仓库分发的材料

模型权重、演示图片、案例和教师参考特征不随此公开仓库分发。请从任课教师或课程平台获取原始 Project 4 学生包（需要课程访问权限），将 `openclip.npz` 放在仓库根目录，将学生包的 `demo_data/` 原样放在根目录。运行需要 `demo_data/cases.json` 与其中引用的 `demo_data/images/` 图片；`python -B test.py --check` 还需要 `demo_data/reference.npz`。不要以 Project 1 的图像权重替代完整权重。

`cache/` 和 `charts/` 自动生成；根目录 `data.csv` 不用于当前演示。以上目录结构包括本地准备的材料，并不表示它们已提交到 GitHub。安装、构建及启动命令均在仓库根目录执行。
