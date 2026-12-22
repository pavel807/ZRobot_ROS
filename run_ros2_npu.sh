#!/bin/bash

CONTAINER_NAME="ros2_jazzy_npu"
IMAGE_NAME="ros2_jazzy_npu_image"

# Цвета для вывода
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== ROS2 Jazzy + RKNPU Launcher ===${NC}"

# 1. Проверка существования образа
if ! sudo docker image inspect $IMAGE_NAME &> /dev/null; then
    echo -e "${RED}Ошибка: Образ '$IMAGE_NAME' не найден!${NC}"
    echo "Сначала выполните: sudo docker build -t $IMAGE_NAME ."
    exit 1
fi

# 2. Логика создания или запуска контейнера
if ! sudo docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo -e "${YELLOW}[INFO] Контейнер не найден. Создаем новый...${NC}"
    
    sudo docker create --name $CONTAINER_NAME \
        --privileged \
        --net=host \
        --ipc=host \
        --pid=host \
        --restart unless-stopped \
        -v /dev:/dev \
        -v /dev/dri:/dev/dri \
        -v /lib/modules:/lib/modules:ro \
        -v /etc/localtime:/etc/localtime:ro \
        -v /lib/aarch64-linux-gnu/librknnrt.so:/lib/aarch64-linux-gnu/librknnrt.so:ro \
        -v /lib/librknnrt.so:/lib/librknnrt.so:ro \
        -v /usr/include/rknn_api.h:/usr/include/rknn_api.h:ro \
        -v /usr/include/rknn_custom_op.h:/usr/include/rknn_custom_op.h:ro \
        -v /usr/include/rknn_matmul_api.h:/usr/include/rknn_matmul_api.h:ro \
        -v /usr/bin/rknn_server:/usr/bin/rknn_server:ro \
        -v /usr/lib/python3/dist-packages/rknnlite:/usr/lib/python3/dist-packages/rknnlite:ro \
        -v /usr/lib/python3/dist-packages/rknnlite-2.3.0.egg-info:/usr/lib/python3/dist-packages/rknnlite-2.3.0.egg-info:ro \
        -v ~/Projects/ZRobot_ROS:/root/Projects/ZRobot_ROS \
        -e DISPLAY=$DISPLAY \
        --workdir /root/ws_ros2 \
        $IMAGE_NAME \
        /bin/bash -c "while true; do sleep 1000; done"
        
    echo -e "${GREEN}[OK] Контейнер создан.${NC}"
else
    echo -e "${GREEN}[OK] Контейнер '$CONTAINER_NAME' уже существует.${NC}"
fi

# 3. Запуск контейнера (если остановлен)
if [ "$(sudo docker inspect -f '{{.State.Running}}' $CONTAINER_NAME)" != "true" ]; then
    echo -e "${YELLOW}[INFO] Запуск контейнера...${NC}"
    sudo docker start $CONTAINER_NAME
fi

# 4. Подключение к контейнере и автозапуск сервисов
echo -e "${GREEN}[INFO] Подключение к контейнеру и запуск сервисов...${NC}"
echo -e "${YELLOW}----------------------------------------${NC}"
echo -e "${YELLOW}Внутри контейнера будет автоматически запущен rknn_server.${NC}"
echo -e "${YELLOW}Для выхода напишите: exit${NC}"
echo -e "${YELLOW}----------------------------------------${NC}"

# Команда exec запускает bash, который сначала стартует сервер, а потом дает оболочку
sudo docker exec -it $CONTAINER_NAME /bin/bash -c "
    echo '>>> Запуск RKNN Server...'
    if ! pgrep -x 'rknn_server' > /dev/null; then
        /usr/bin/rknn_server &
        sleep 1
        echo '>>> RKNN Server запущен.'
    else
        echo '>>> RKNN Server уже работает.'
    fi
    echo '>>> Инициализация среды ROS2...'
    source /opt/ros/jazzy/setup.bash
    echo '>>> Готово! Добро пожаловать в ROS2 Jazzy + RKNPU.'
    echo ''
    exec /bin/bash
"
