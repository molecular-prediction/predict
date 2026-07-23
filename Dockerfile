FROM python:3.11-slim

WORKDIR /app

# 换国内源：apt → 阿里云
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources

# 安装 RDKit 需要的系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libsm6 \
    libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# 先复制依赖文件，利用 Docker 缓存层
COPY requirements.txt .

# 用清华镜像安装 Python 依赖
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt

# 复制应用代码
COPY app.py .
COPY gnr_service.py .
COPY gnr_graph.py .
COPY gnr_pathfinder.py .
COPY gnr_smiles.py .
COPY gnr_visualizer.py .
COPY gnr_types.py .
COPY gnr_main.py .
COPY llm_provider.py .
COPY templates/ ./templates/
COPY static/ ./static/
COPY smile/ ./smile/

# 创建输出目录
RUN mkdir -p photo predict_smile_raw predict_smile_capped monomer_imgs

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
