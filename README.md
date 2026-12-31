# NUC + Acer Expert 0.9.1

Экспериментальная сборка для одного потока Qwen4Exp на двух компьютерах. Генерация одного токена остаётся на NUC. Модель и ключи доступа в репозиторий не входят.

## Сборка

В Linux x86-64 с GCC 14, CMake, Ninja, Python 3 и Zig 0.14.1 выполните из корня проекта следующую команду. Замените user@host своим логином и именем NUC.

```bash
bash package.sh user@host
```

Перенесите START.cmd, каталоги Acer и NUC в одну папку Windows. Перед запуском прочитайте README_RU.txt. В рабочем чате сборка не проверена. Запускать с одним слотом, только по выделенному кабелю. Протокол без шифрования и аутентификации. Не открывайте порт извне.

## Разработка

В engine/src/models/qwen4exp.cpp находится граф внимания, в engine/expert/expert.cpp диспетчер и калибровка, в engine/expert/tiles.hpp резервный расчёт. В vendor находятся части одного сжатого архива остальных исходников сборки b13368 и заголовков Vulkan. bash prepare.sh проверяет SHA256 и извлекает их без замены файлов проекта в Git. Изменения в извлечённых файлах перед повторной распаковкой сохраните отдельно.

## Проверка после сборки

```bash
bash Tests/check.sh
cd Tests
export PYTHONPATH=../engine/gguf-py
python3 ../engine/expert/tiny.py ple.gguf --qsa --ple
python3 stall_load.py ../NUC/llama-server ./worker ple.gguf
python3 stall_pipeline.py ../NUC/llama-server ./worker ple.gguf
python3 drop_pipeline.py ../NUC/llama-server ./worker ple.gguf
python3 ../engine/expert/tiny.py deep.gguf --qsa --ple --deep
python3 http_test.py ../NUC/llama-server ./worker deep.gguf --deep
```

Для генерации тестовых весов нужны NumPy и зависимости gguf-py. Эти тесты используют два процесса Linux. Их результаты не измеряют скорость реального Acer.
