# Базовый образ ROS 2 Jazzy
FROM ros:jazzy-ros-base

# Метаданные
LABEL maintainer="Pavel Labushev"
LABEL description="ROS2 Jazzy on Rock Pi 5B with RKNPU 2.3.2 Auto-Start"

# Переменные окружения для ROS2 и Fast DDS
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ENV FASTRTPS_DEFAULT_PROFILES_FILE=/opt/ros/jazzy/share/fastdds_profiles.xml
ENV DEBIAN_FRONTEND=noninteractive

# 1. Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    python3-colcon-common-extensions \
    python3-pip \
    python3-dev \
    i2c-tools \
    libgpiod-dev \
    wget \
    curl \
    git \
    procps \
    vim \
    && rm -rf /var/lib/apt/lists/*

# 2. Настройка профиля Fast DDS
RUN mkdir -p /opt/ros/jazzy/share/
COPY fastdds_profiles.xml /opt/ros/jazzy/share/fastdds_profiles.xml

# 3. Установка Python пакетов (OpenCV)
# Используем флаги для обхода защиты системных пакетов
RUN pip3 install --no-cache-dir opencv-python-headless --break-system-packages --ignore-installed

# 4. Установка RKNN Toolkit Lite 2 (v2.3.2)
# Копируем wheel-файл из локальной папки проекта в образ
# Убедись, что запускаешь docker build из папки, где лежит rknn-toolkit2
COPY rknn-toolkit2/rknn-toolkit-lite2/packages/rknn_toolkit_lite2-2.3.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl /tmp/

RUN pip3 install /tmp/rknn_toolkit_lite2-2.3.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl --break-system-packages && \
    rm /tmp/*.whl

# 5. Создание скрипта автозапуска (ENTRYPOINT)
# Этот скрипт запускает rknn_server и активирует ROS2 при старте контейнера
RUN echo '#!/bin/bash\n\
\n\
echo ">>> [ENTRYPOINT] Starting RKNN Server..."\n\
if [ -f "/usr/bin/rknn_server" ]; then\n\
    if ! pgrep -x "rknn_server" > /dev/null; then\n\
        /usr/bin/rknn_server &\n\
        sleep 1\n\
        echo ">>> [ENTRYPOINT] RKNN Server started."\n\
    else\n\
        echo ">>> [ENTRYPOINT] RKNN Server already running."\n\
    fi\n\
else\n\
    echo ">>> [ENTRYPOINT] Warning: rknn_server not found. Mount it via -v flag."\n\
fi\n\
\n\
echo ">>> [ENTRYPOINT] Sourcing ROS2 environment..."\n\
source /opt/ros/jazzy/setup.bash\n\
\n\
echo ">>> [ENTRYPOINT] Ready! Executing command: $@"\n\
exec "$@"\n\
' > /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Устанавливаем ENTRYPOINT
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

# Рабочая директория
WORKDIR /root/ws_ros2

# Команда по умолчанию
CMD ["/bin/bash"]
