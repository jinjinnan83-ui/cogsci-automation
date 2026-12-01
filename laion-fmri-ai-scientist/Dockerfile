ARG BASE_IMAGE=pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
FROM ${BASE_IMAGE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLBACKEND=Agg
RUN pip install --no-cache-dir numpy scipy scikit-learn pandas matplotlib pillow h5py nibabel torchvision==0.19.1
WORKDIR /code
