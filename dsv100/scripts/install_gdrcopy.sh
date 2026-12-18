#!/bin/bash
set -e
KV=$(uname -r)
SRC=/tmp/gdrcopy-src

# Kernel module into the running kernel's tree.
install -d /lib/modules/$KV/extra
install -m 0644 $SRC/src/gdrdrv/gdrdrv.ko /lib/modules/$KV/extra/gdrdrv.ko
/sbin/depmod -a

# Load at boot, after nvidia.
printf 'gdrdrv\n' > /etc/modules-load.d/gdrcopy.conf

# User library.
install -d /usr/local/lib /usr/local/include
install -m 0644 $SRC/src/libgdrapi.so.2.7 /usr/local/lib/
ln -sf libgdrapi.so.2.7 /usr/local/lib/libgdrapi.so.2
ln -sf libgdrapi.so.2 /usr/local/lib/libgdrapi.so
install -m 0644 $SRC/include/gdrapi.h /usr/local/include/
printf '/usr/local/lib\n' > /etc/ld.so.conf.d/gdrcopy.conf
/sbin/ldconfig

# udev rule already installed by install_gdrdrv_udev.sh; re-assert it.
install -m 0644 $SRC/packages/udev/rules.d/70-gdrdrv.rules /etc/udev/rules.d/70-gdrdrv.rules
udevadm control --reload-rules
udevadm trigger --subsystem-match=module --action=add || true

echo "=== verify ==="
ls -l /lib/modules/$KV/extra/gdrdrv.ko /usr/local/lib/libgdrapi.so.2.7 /dev/gdrdrv
/sbin/modinfo gdrdrv.ko 2>/dev/null | head -3 || /sbin/modinfo /lib/modules/$KV/extra/gdrdrv.ko | head -3
