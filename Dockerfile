# ===== 构建阶段 =====
FROM python:3.11-slim AS builder

WORKDIR /app

# 安装 RDKit 需要的系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

# 先复制依赖文件，利用 Docker 缓存层
COPY requirements.txt .

# 安装 Python 依赖到临时目录
RUN pip install --no-cache-dir --target=/install -r requirements.txt

# ===== 运行阶段 =====
FROM python:3.11-slim

WORKDIR /app

# 安装运行时需要的系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 \
    libxext6 \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

# 从构建阶段复制已安装的依赖
COPY --from=builder /install /usr/local/lib/python3.11/site-packages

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

# 创建输出目录（运行时也会自动创建）
RUN mkdir -p photo predict_smile_raw predict_smile_capped monomer_imgs

EXPOSE 8000

# 启动服务
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
