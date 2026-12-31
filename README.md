# NUC + Acer Expert 0.9.5

Экспериментальная сборка для одного потока Qwen4Exp на двух компьютерах. Генерация одного токена остаётся на NUC. Модель и ключи доступа в репозиторий не входят.

## Vulkan в 0.9.5

В режиме авто движок сравнивает CPU и два варианта Vulkan после прогрева отдельно для каждого слоя. Реализованы ограниченное ожидание fence с переходом на CPU, многослойный LRU-кэш, контроль бюджета кучи, импорт совместимых входов и весов Acer, адаптивный тайм-аут RUN. Подробности и параметры в README_RU.txt. Результаты моделирования и границы проверок в evidence/BUILD095.md.

Оба варианта SPIR-V встроены. Для изменения шейдера выполните `python3 engine/expert/embed.py` с установленным glslc до сборки. Тесты в Tests запускаются последовательно через `bash gpu.sh` и `python3 vulkan_cache.py ./worker` и `python3 modes95.py ./worker`. Последняя проверка рассчитана на программный Vulkan с выполнением тяжёлого блока дольше 1 мс. Переменная VK_TEST_ROOT указывает на каталог usr тестовой Mesa. EX9_VK_PORTABLE=1 принудительно выбирает вариант без подгрупп.

## Первая загрузка

При создании контекста Qwen4Exp начинается фоновая подготовка весов по одному слою. Копирование, SHA-256 и передача выполняются вне вычислительного потока. Во время загрузки доступен локальный расчёт. Последний слой подгружается по требованию. Установочная проверка остаётся синхронной. См. evidence/BUILD093.md.

## Восстановление соединения

После обрыва соединения работающий помощник сохраняет банки весов в ОЗУ. Для формата протокола 9 добавлена согласуемая операция RESUME. При совпадении трёх SHA-256 и геометрии передаётся только недостающий хвост. При перезапуске помощника память освобождается. Подробности и переход с 0.9.1 в README_RU.txt.

## Настройка Vulkan

Откройте START.cmd и нажмите G. Вариант 1 проверяет Radeon и при необходимости запрашивает подходящее обновление драйвера через Windows Update. Вариант 2 подготавливает контейнер Intel с Mesa, проверяет Vulkan и переключает чат. Вариант 3 возвращает прежний контейнер. Подробности и ограничения в README_RU.txt. Windows и Docker на физической паре не проверены.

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
python3 -B Tests/vulkan_setup.py
bash Tests/check.sh
g++ -std=c++17 -mavx2 -mfma -mf16c -O2 Tests/policy95.cpp -Iengine/ggml/include -Iengine/ggml/src -o build/policy95 -ldl
build/policy95
cd Tests
export PYTHONPATH=../engine/gguf-py
python3 ../engine/expert/tiny.py ple.gguf --qsa --ple
python3 resume.py ./worker
python3 resume_engine.py ../NUC/llama-server ./worker ple.gguf
python3 stall_load.py ../NUC/llama-server ./worker ple.gguf
python3 stall_pipeline.py ../NUC/llama-server ./worker ple.gguf
python3 drop_pipeline.py ../NUC/llama-server ./worker ple.gguf
python3 ../engine/expert/tiny.py deep.gguf --qsa --ple --deep
python3 http_test.py ../NUC/llama-server ./worker deep.gguf --deep
```

Для генерации тестовых весов нужны NumPy и зависимости gguf-py. Эти тесты используют два процесса Linux. Их результаты не измеряют скорость реального Acer.
