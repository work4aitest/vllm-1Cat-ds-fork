#!/bin/bash
dmesg -C
modprobe -v nvidia-peermem
echo "modprobe rc=$?"
dmesg
