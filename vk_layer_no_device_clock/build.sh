#!/bin/bash
# 编译 Vulkan 层，需要 gcc 和 libvulkan-dev（apt-get install -y libvulkan-dev）
cd "$(dirname "$0")"
gcc -O2 -Wall -fPIC -shared -fvisibility=hidden -o libVkLayer_no_device_clock.so no_device_clock.c
