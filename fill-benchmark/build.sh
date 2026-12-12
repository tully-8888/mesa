#!/bin/bash
set -euo pipefail
# Run from a fresh benchmark directory with the Mesa repository as $1.
mkdir src
git -C "$1" archive 509dfc8608f068f41b8d6f70b9e5db84ee4a64e6 | tar -xf - -C src
meson setup build src --buildtype=release -Db_ndebug=true -Dplatforms=x11,wayland -Dgallium-drivers= -Dvulkan-drivers=asahi -Degl=disabled -Dgbm=disabled -Dglx=disabled -Dllvm=enabled -Dshared-llvm=enabled -Dbuild-tests=true -Dlibunwind=disabled -Dvalgrind=disabled -Dzstd=enabled
f=src/asahi/vulkan/hk_cmd_meta.c
for side in base new final; do
 case "$side" in
  new) git -C "$1" show fb3d8b1eee174798d4415e72e5484d66d06e9fd1:$f >src/$f ;;
  final) git -C "$1" show 6e60a370926a9c0a86d1394c5df87c10894bbdca:$f >src/$f ;;
 esac
 ninja -C build -j12 src/asahi/vulkan/libvulkan_asahi.so
 cp build/src/asahi/vulkan/libvulkan_asahi.so "$side.so"
done
meson test -C build -j8 --print-errorlogs '*hk_compute_only_copy*' '*hk_g17p_linear_slice_copy*'
