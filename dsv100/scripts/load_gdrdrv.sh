#!/bin/bash
cd /tmp/gdrcopy-src/src/gdrdrv || exit 1
insmod ./gdrdrv.ko
echo "insmod rc=$?"
lsmod | grep -E "^gdrdrv" || echo "gdrdrv not loaded"
ls -l /dev/gdrdrv 2>/dev/null || echo "/dev/gdrdrv missing"
dmesg -C
