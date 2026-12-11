from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from retrieval import Retrieval
from fastapi import UploadFile, File, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, UnidentifiedImageError
from fastapi.staticfiles import StaticFiles
from visualization import plot_scores
from uuid import uuid4
from fastapi.responses import FileResponse

# 创建FastAPI应用
app = FastAPI()
# 获取项目根目录
BASE_DIR = Path(__file__).resolve().parent

# 将图库图片映射为网页可访问的资源
app.mount(
    "/gallery",
    StaticFiles(directory=BASE_DIR / "demo_data/images"),
    name="gallery"
)
# 创建存放柱状图的文件夹
CHART_DIR = BASE_DIR / "charts"
CHART_DIR.mkdir(exist_ok=True)

# 配置柱状图的网页访问路径
app.mount(
    "/charts",
    StaticFiles(directory=CHART_DIR),
    name="charts"
)


# 生成柱状图并返回网页访问地址
def create_chart(scores):

    filename = f"{uuid4().hex}.png"

    output_path = CHART_DIR / filename

    plot_scores(scores, output_path)

    return f"/charts/{filename}"
# 加载CLIP模型和图文特征库
print('正在加载CLIP模型……')

retriever = Retrieval()

print('CLIP模型加载成功！')


# 定义首页访问路径
@app.get("/", response_class=HTMLResponse)
@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse(
        BASE_DIR / "templates/index.html",
        media_type="text/html"
    )
@app.get("/search/text")
@app.get("/search/text")
def search_text(query: str):

    # 1. 计算所有图片的相似度
    scores = retriever.text_to_image(query)

    # 2. 获取排名前三的结果
    results = retriever.get_results(scores, top_k=3)

    # 3. 生成相似度柱状图
    chart_url = create_chart(scores)

    # 4. 返回检索结果和柱状图地址
    return {
        "query": query,
        "scores": scores.tolist(),
        "results": results,
        "chart": chart_url
    }
@app.post("/search/image")
def search_image(file: UploadFile = File(...)):

    # 1. 读取上传的图片，限制大小为10MB
    content = file.file.read(10 * 1024 * 1024 + 1)

    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(413, "图片不能超过10MB")

    # 2. 创建临时目录
    with TemporaryDirectory() as folder:

        image_path = Path(folder) / "query_image"

        # 3. 保存上传的图片
        image_path.write_bytes(content)

        # 4. 检查是否为有效图片
        try:
            with Image.open(image_path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(400, "请上传有效图片")

        # 5. 计算图片与文字的相似度
        scores = retriever.image_to_text(image_path)

        # 6. 获取前三名检索结果
        results = retriever.get_results(scores, top_k=3)

         # 7. 生成相似度柱状图
        chart_url = create_chart(scores)

        # 8. 返回检索结果和柱状图地址
        return {
             "filename": file.filename,
             "scores": scores.tolist(),
             "results": results,
             "chart": chart_url
         }