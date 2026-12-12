#!/bin/bash
set -euo pipefail
for side in base new final; do
 sudo -n timeout 30 bpftrace -q -c "/usr/bin/setpriv --reuid=$(id -u) --regid=$(id -g) --init-groups -- /usr/bin/env HOME=$HOME VK_DRIVER_FILES=$PWD/$side.json $PWD/fill" -e "uprobe:$1/$side.so:hk_xfer_fillbuffer { @fills=count(); } uprobe:$1/$side.so:vk_meta_fill_buffer_addr { @generic[arg3]=count(); }" |grep '^@' | tee "$side.trace"
done
