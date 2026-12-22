import onnx

# Настройки
input_onnx = 'osnet_x0_25_msmt17.onnx'
output_onnx = 'osnet_x0_25_opset17.onnx'
target_opset = 17

def change_opset_version():
    # 1. Загружаем существующую модель
    print(f"Загрузка модели {input_onnx}...")
    model = onnx.load(input_onnx)
    
    # Проверяем текущий opset (информационно)
    current_opset = model.opset_import[0].version
    print(f"Текущая версия Opset: {current_opset}")

    # 2. Конвертируем версию Opset
    # Метод version_converter.convert_version пересчитывает узлы под новый стандарт
    print(f"Конвертация в Opset {target_opset}...")
    try:
        from onnx import version_converter
        converted_model = version_converter.convert_version(model, target_opset)
        
        # 3. Сохраняем результат
        onnx.save(converted_model, output_onnx)
        print(f"Успех! Модель сохранена как {output_onnx}")
        
    except Exception as e:
        print(f"Ошибка при конвертации: {e}")
        print("Попробуйте экспортировать модель заново из PyTorch с параметром opset_version=17.")

if __name__ == "__main__":
    change_opset_version()
