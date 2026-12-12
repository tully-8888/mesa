#!/bin/bash
set -euo pipefail
cc -O2 fill.c -lvulkan -o fill
for side in base new final; do
 lib=$(realpath "$1/$side.so")
 sha256sum "$lib" |cut -d' ' -f1 >"$side.sha256"
 sed "s|/usr/lib/libvulkan_asahi.so|$lib|" /usr/share/vulkan/icd.d/asahi_icd.aarch64.json >"$side.json"
 VK_DRIVER_FILES=$PWD/$side.json timeout 35 ./fill >"$side.check"
 : >"$side.timing"
done
for side in base new final final new base new final base base final new final base new new base final; do
 VK_DRIVER_FILES=$PWD/$side.json timeout 50 ./fill timed >>"$side.timing"
done
python summary.py
