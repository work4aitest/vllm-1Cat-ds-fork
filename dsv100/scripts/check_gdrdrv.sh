#!/bin/bash
echo "=== dmesg tail ==="
dmesg | grep -i gdr | tail -10
echo "=== /proc/devices gdrdrv ==="
grep -i gdr /proc/devices
echo "=== lsmod ==="
lsmod | grep -E "^gdrdrv|^nvidia "
