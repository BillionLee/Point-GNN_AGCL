# 使用基于 CUDA 10.1 的 Ubuntu 18.04 镜像
FROM dabinjeong/cuda:10.1-cudnn7-devel-ubuntu18.04

# 安装 Python 3.7
RUN apt-get update && apt-get install -y \
    python3.7 \
    python3.7-dev \
    python3.7-distutils \
    python3-pip \
    && apt-get clean

# 设置 Python 3.7 为默认的 python3
RUN ln -sf /usr/bin/python3.7 /usr/bin/python3

# 升级 pip
RUN python3 -m pip install --upgrade pip

# 设置工作目录
WORKDIR /workspace

# 将离线下载的包复制到容器中
COPY offline_packages /offline_packages

# 安装离线包依赖
RUN dpkg -i /offline_packages/*.deb || apt-get install -f -y

# 安装基础依赖
RUN export DEBIAN_FRONTEND=noninteractive && \
    sed -i 's|http://archive.ubuntu.com/ubuntu/|https://mirrors.aliyun.com/ubuntu/|' /etc/apt/sources.list && \
    apt-get update && apt-get install -y --no-install-recommends \
    git \
    cmake \
    build-essential \
    libgl1-mesa-glx \
    wget \
    curl \
    libopencv-dev \
    libopenblas-dev \
    --fix-missing && apt-get clean && rm -rf /var/lib/apt/lists/*

# 安装 tensorflow-gpu 1.15.0
RUN pip3 install --no-cache-dir tensorflow-gpu==1.15.0

# 安装项目依赖
RUN pip3 install --no-cache-dir \
    opencv-python \
    open3d-python==0.7.0.0 \
    scikit-learn \
    tqdm \
    shapely


# 设置数据集路径
ENV DATASET_PATH=/media/dell/lxp_data/data/datasets/KITTI/KITTI_pointgnn_datasets

# 设置容器启动时执行的命令
CMD ["bash"]
