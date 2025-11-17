FROM ubuntu:18.04

ENV DEBIAN_FRONTEND=noninteractive

# Install dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    wget \
    libopenblas-dev \
    liblapack-dev \
    libopencv-dev \
    libtbb-dev \
    libboost-all-dev \
    && rm -rf /var/lib/apt/lists/*

# Build dlib 19.13 from source (required by OpenFace)
WORKDIR /opt
RUN wget http://dlib.net/files/dlib-19.13.tar.bz2 && \
    tar xf dlib-19.13.tar.bz2 && \
    cd dlib-19.13 && \
    mkdir build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=RELEASE && \
    make -j$(nproc) && \
    make install && \
    cd ../.. && rm -rf dlib-19.13 dlib-19.13.tar.bz2

# Clone and build OpenFace
WORKDIR /opt
RUN git clone https://github.com/TadasBaltrusaitis/OpenFace.git
WORKDIR /opt/OpenFace

# Patch CMakeLists.txt to accept OpenCV 3.2 and GCC 7
RUN sed -i 's/find_package( OpenCV 4.0 REQUIRED/find_package( OpenCV 3.2 REQUIRED/' CMakeLists.txt && \
    sed -i 's/MESSAGE(FATAL_ERROR "Need a 8.0 or newer GCC compiler/#MESSAGE(FATAL_ERROR "Need a 8.0 or newer GCC compiler/' CMakeLists.txt

# Download models
RUN bash download_models.sh

# Build OpenFace
RUN mkdir build && cd build && \
    cmake -D CMAKE_BUILD_TYPE=RELEASE .. && \
    make -j$(nproc)

# Add binaries to PATH
ENV PATH="/opt/OpenFace/build/bin:${PATH}"

WORKDIR /data
