from rknn.api import RKNN
import os

# Файлы
INPUT_MODEL = 'osnet_x0_25_opset17.onnx'
OUTPUT_MODEL = 'osnet_x0_25_rk3588.rknn'

def convert():
    rknn = RKNN(verbose=True)

    # 1. Конфигурация (Важно: указать rk3588)
    print('--> Config model')
    rknn.config(
        mean_values=[[123.675, 116.28, 103.53]], # Стандарт для OSNet
        std_values=[[58.395, 57.12, 57.375]],
        target_platform='rk3588'
    )

    # 2. Загрузка вашего нового ONNX Opset 17
    print('--> Loading ONNX model')
    ret = rknn.load_onnx(model=INPUT_MODEL)
    if ret != 0:
        print('Load failed!'); return

    # 3. Сборка (do_quantization=False для режима FP16)
    print('--> Building model (FP16)...')
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print('Build failed!'); return

    # 4. Экспорт
    print('--> Exporting RKNN model')
    ret = rknn.export_rknn(OUTPUT_MODEL)
    if ret != 0:
        print('Export failed!'); return

    print(f'Успех! Файл {OUTPUT_MODEL} создан и готов к работе на NPU.')
    rknn.release()

if __name__ == '__main__':
    convert()
