# Vulkan 1 для Expert 0.9.1

* VulkanProbe.exe собран из Acer/probe.c через Zig для Windows x86-64. Проверены формат PE32+, импорты и соответствие SHA256 в Vulkan.ps1.
* Все три сценария PowerShell разобраны tree-sitter. Выполнение в Windows, UAC, Windows Update и физическая Radeon не проверены.
* Tests/vulkan_setup.py проверяет разбор vulkaninfo, ограничение устройства и прав Docker и возврат старого контейнера при ошибках проверки Intel, запуска и готовности сервера. Использована имитация Docker. Настоящие Docker Engine, apt и Iris Xe в среде проверки отсутствовали.
* Tests/installer_test.py прошёл на двух исходных версиях в симуляции.
* Tests/gpu.sh завершился EX9 graph tests passed на программной реализации Vulkan Mesa llvmpipe. Это проверка вычислений без замера ускорения.
