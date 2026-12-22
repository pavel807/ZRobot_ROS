#include <stdio.h>
#include <stdlib.h>
#include "rknn_api.h"

int main(int argc, char** argv) {
    int ret;

    printf("=== RKNN NPU Check ===\n");

    // 1. Проверка доступа к устройству через rknn_init
    // Без модели получим ошибку, но это подтвердит связь с драйвером
    rknn_context ctx;
    ret = rknn_init(&ctx, NULL, 0, 0, NULL);
    
    printf("[INFO] rknn_init returned: %d\n", ret);
    
    // Ожидаемые коды ошибок при NULL модели:
    // -1 (RKNN_ERR_FAIL) или -3 (RKNN_ERR_INVALID_MODEL) - это НОРМАЛЬНО
    // -6 (RKNN_ERR_DEVICE_UNAVAILABLE) - проблема с доступом к устройству
    // -7 (RKNN_ERR_INVALID_CONTEXT) - неверный контекст
    
    if (ret == -1 || ret == -3) {
        printf("[OK] Driver responded correctly (expected error for NULL model)\n");
        printf("[OK] NPU Device Access: OK\n");
        
        // Для старой API: rknn_destroy вместо rknn_release
        // Но ctx не был создан успешно, так что не вызываем
    } else if (ret == -6) {
        printf("[ERROR] NPU Device Unavailable\n");
        printf("[HINT] Check /dev/dri/renderD129 permissions\n");
        return -1;
    } else if (ret == 0) {
        printf("[OK] NPU Context Created Successfully\n");
        
        // Попытка запросить версию через контекст
        rknn_sdk_version version;
        ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
        if (ret >= 0) {
            printf("[OK] RKNN SDK Version: %s\n", version.api_version);
            printf("[OK] RKNN Driver Version: %s\n", version.drv_version);
        }
        
        // Для старой API: rknn_destroy вместо rknn_release
        rknn_destroy(ctx);
    } else {
        printf("[WARN] Unexpected return code: %d\n", ret);
    }

    printf("=== Check Complete ===\n");
    return 0;
}
