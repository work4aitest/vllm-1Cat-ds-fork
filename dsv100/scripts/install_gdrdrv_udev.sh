#!/bin/bash
set -e
install -m 0644 /tmp/gdrcopy-src/packages/udev/rules.d/70-gdrdrv.rules /etc/udev/rules.d/70-gdrdrv.rules
mknod -m 0666 /dev/gdrdrv c 509 0 2>/dev/null || true
ls -l /dev/gdrdrv
echo "=== udev reload ==="
udevadm control --reload-rules 2>/dev/null && echo "reloaded" || echo "udevadm reload failed"
