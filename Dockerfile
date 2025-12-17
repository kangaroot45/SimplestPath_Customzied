# Use NVIDIA CUDA 12.9 runtime with Ubuntu 22.04
FROM nvidia/cuda:12.6-runtime-ubuntu22.04

# Install PostGIS and dependencies
RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y \
    postgresql-14 \
    postgresql-14-postgis-3 \
    postgresql-14-postgis-3-scripts \
    postgresql-14-pgrouting \
    postgresql-contrib-14 \
    locales \
    osm2pgsql \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    && localedef -i ko_KR -c -f UTF-8 -A /usr/share/locale/locale.alias ko_KR.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# Install Python GPU dependencies for CUDA 12.x
RUN pip3 install --no-cache-dir \
    cupy-cuda12x \
    numpy \
    psycopg2-binary \
    tqdm

# Set environment variables for Korean locale and GPU
ENV LANG=ko_KR.UTF-8
ENV LC_ALL=ko_KR.UTF-8
ENV CUDA_VISIBLE_DEVICES=all

# Set up PostgreSQL data directory
ENV PGDATA=/var/lib/postgresql/data
RUN mkdir -p $PGDATA && chown postgres:postgres $PGDATA

# Switch to postgres user for database operations
USER postgres
