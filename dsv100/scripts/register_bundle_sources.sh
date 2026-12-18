#!/bin/bash
set -e
cd /opt/dsv100-bundle/src

# Register the T07 source tree that is now HEAD of src-pp2.
sha256sum src-pp2-d24b096dcca2-t07.tar.gz

# Vendor the gdrcopy tree we built and installed from, so the offline bundle can
# rebuild the driver and the user library without network access.
if [ ! -f gdrcopy-2.7.tar.gz ]; then
  tar -C /tmp --exclude='*.o' --exclude='*.ko' --exclude='*.mod*' \
      --exclude='Module.symvers' --exclude='modules.order' \
      --exclude='gdrcopy_*' -czf gdrcopy-2.7.tar.gz gdrcopy-src
  tar -tzf gdrcopy-2.7.tar.gz | wc -l
fi
sha256sum gdrcopy-2.7.tar.gz
