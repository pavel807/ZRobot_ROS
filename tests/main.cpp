#include <iostream>
#include <cstdio>
#include "rknn_api.h"

int main() {
    printf("--- Start NPU Check ---\n"); // Используем printf для надежности
    
    rknn_context ctx = 0;
    int ret;

    // Пробуем инициализацию БЕЗ указания пути (стандарт для новых библиотек)
    // Если это не сработает, попробуем с путем
    ret = rknn_init(&ctx, NULL, 0, 0, NULL);
    
    if (ret < 0) {
        printf("Init with NULL failed (code %d), trying /dev/dri/renderD129...\n", ret);
        const char* node = "/dev/dri/renderD129";
        ret = rknn_init(&ctx, (void*)node, 0, 0, NULL);
    }

    if (ret < 0) {
        printf("CRITICAL ERROR: rknn_init failed with code: %d\n", ret);
        printf("Check 'dmesg | grep rknpu' for hardware errors.\n");
        return -1;
    }

    printf("NPU Context Initialized Successfully!\n");

    rknn_sdk_version sdk_ver;
    ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &sdk_ver, sizeof(sdk_ver));

    if (ret >= 0) {
        printf("========================================\n");
        printf("API Version: %s\n", sdk_ver.api_version);
        printf("DRV Version: %s\n", sdk_ver.drv_version);
        printf("========================================\n");
    } else {
        printf("Query failed! Error code: %d\n", ret);
    }

    rknn_destroy(ctx);
    printf("Done.\n");
    return 0;
}
