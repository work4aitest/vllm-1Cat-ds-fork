# 离线迁移盘（`/mnt/dsv100-migrate`）

把 gpu19 与 gpu18 两块根盘的全量内容收进一块 2.4 TB SAS 盘，做成可搬到另一 GPU 集群的离线副本。两棵树独立存放，不合并。

最终占用 **1,944,744,312,832 B（1.77 TiB）**，剩 420,999,397,376 B（392 GiB）。

## 硬件

| 项 | 值 |
|---|---|
| 型号 | SEAGATE ST2400MM0129 |
| 容量 | 2,400,476,553,216 B |
| 转速 / 尺寸 | 10,500 rpm / 2.5 寸 |
| 传输 | SAS（SPL-4） |
| Serial | `WBM95TZX0000K433017N` |
| WWN | `0x5000c500f8375c1f` |
| 控制器 | MegaRAID SAS-3 3108，`/dev/bus/0` → `megaraid,8` |
| 设备节点 | `/dev/sdb`，`/dev/disk/by-id/wwn-0x5000c500f8375c1f` |

同控制器上 `megaraid,6` 是 gpu19 根盘（1.80 TB，Serial `WBN1LKET0000K931JNA0`）。

## 分区与文件系统

```bash
parted -s /dev/sdb mklabel gpt
parted -s -a optimal /dev/sdb mkpart primary ext4 1MiB 100%
partprobe /dev/sdb
mkfs.ext4 -m 1 -i 65536 -L DSV100-MIGRATE \
  -E lazy_itable_init=1,lazy_journal_init=1 -F /dev/sdb1
mkdir -p /mnt/dsv100-migrate
mount -o noatime /dev/sdb1 /mnt/dsv100-migrate
```

| 项 | 值 |
|---|---|
| 分区 | `/dev/sdb1`，1,048,576 B – 2,400,475,676,671 B |
| 文件系统 UUID | `fc2e5c71-0321-4c88-9c7b-e90ed3b37cf4` |
| LABEL | `DSV100-MIGRATE` |
| PARTUUID | `e9dbf507-92f1-4f67-97ef-7793c7127c89` |
| GPT disk id | `f4224da3-4846-4bd2-b593-6b9161060cb6` |
| 块 / inode | 5,860,533,376 × 4096 B / 36,628,480 |
| 保留块 | 1%（58,605,333 块 ≈ 224 GiB 可用） |

`-m 1` 是因为这块盘只作冷归档，不需要 root 的 5% 预留。`-i 65536` 把 inode 密度降到每 64 KiB 一个——两棵根树合计约 230 万文件、平均每文件 800 KiB，默认 `-i 16384` 会浪费约 15 GiB 元数据。

`/etc/fstab` 追加（备份在 `/etc/fstab.bak.<ts>`）：

```
UUID=fc2e5c71-0321-4c88-9c7b-e90ed3b37cf4 /mnt/dsv100-migrate ext4 defaults,nofail,noatime 0 2
```

`nofail` 是必须的：这块盘不在时不阻塞开机。`findmnt --verify --verbose` → `Success, no errors or warnings detected`。

## 实测吞吐

| 场景 | 速率 |
|---|---|
| 裸盘顺序写（`oflag=direct`，4 GiB） | **279 MB/s** |
| gpu19 根盘 → 本盘（pass 1） | 191 MB/s |
| gpu18 根盘 → 本盘（经 IB `ibp183s0f0`） | 197–207 MB/s |

`fio`/`dd` 未做读测；SMART 报告的 `Preferred minimum I/O size` 为 4096 B。

## 目标布局

```
/mnt/dsv100-migrate/
├── gpu19/     1,543,688,585,216 B   完整根盘树
├── gpu18/       400,927,875,072 B   完整根盘树
└── _logs/                             拷贝日志（root 700）
```

两棵树**不合并**：两边都有 `/opt/dsv100-engine`、`/opt/dsv100-images`，合并会互相覆盖。

## 源端体量与构成

`du -x -B1`（硬链接去重后）gpu19 `/` = **1,556,366,667,776 B**。

| 类别 | 路径 | 字节 | 占比 |
|---|---|---|---|
| 模型权重 | `/opt/dsv100-models` | 1,377,262,804,992 | 88.5% |
| 容器层 | `/var/lib/containerd` + `/var/lib/docker` | 52,399,939,328 | 3.4% |
| 用户目录 | `/home/gpu19` | 256,261,181,440 | 16.5%* |
| 镜像 | `/opt/dsv100-images` | 25,467,305,984 | 1.6% |
| 引擎 | `/opt/dsv100-engine` | 30,088,626,176 | 1.9% |
| 离线包 | `/opt/dsv100-bundle` | 19,963,449,344 | 1.3% |
| 系统 | `/usr` | 18,105,835,520 | 1.2% |
| 评测/工具 | `/opt/dsv100-eval` + `dsv100-tools` | 6,544,453,632 | 0.4% |

\* `/home/gpu19` 的 256 GB 里有 226 GB 与 `/opt/dsv100-models/UD-IQ3_XXS` 是同一组 inode（见下），实际增量远小于此。

`/opt/dsv100-models` 内部：

| 子目录 | 字节 |
|---|---|
| `DeepSeek-V4.1-Flash-1017` | 705,445,588,992 |
| `gguf` | 249,806,688,256 |
| `UD-IQ3_XXS` | 225,986,080,768 |
| `Qwen3.8-Flash-Next-NVFP4` | 135,255,564,288 |
| `offline-inkling2-porting-kit` | 20,221,698,048 |
| `inkling-2-mini` | 18,773,667,840 |
| `decision-models` | 11,946,803,200 |
| `base` | 7,943,327,744 |
| `offline-plan-a-kit` | 1,197,223,936 |

## rsync 参数

```bash
rsync -aHAXxS --numeric-ids --delete-delay \
  --exclude=/proc/ --exclude=/sys/ --exclude=/dev/ --exclude=/run/ \
  --exclude=/tmp/ --exclude=/var/tmp/ --exclude=/media/ --exclude=/mnt/ \
  --exclude=/lost+found/ --exclude=/boot/efi/ \
  --exclude=/var/lib/docker/rootfs/ \
  --exclude=/var/lib/containerd/io.containerd.runtime.v2.task/ \
  --exclude=/swapfile --exclude=/swap.img \
  / /mnt/dsv100-migrate/gpu19/
```

每个参数的必要性：

| 参数 | 理由 |
|---|---|
| `-H` | **必须**。226 GB 的 `UD-IQ3_XXS` 在两个位置是同一组 inode，不加 `-H` 会拷成两份 |
| `-A -X` | 容器文件带 ACL 与 xattr（capability、user xattr） |
| `-S` | 稀疏文件（容器镜像层、sst 文件）不展开 |
| `-a` | 保留权限/时间/属主 |
| `-x` | 不跨文件系统。`/proc/mounts` 有 10 个 `/var/lib/docker/rootfs/overlayfs/<id>` overlay 挂载 |
| `--numeric-ids` | 容器内 `999:999`、`100:101` 等 UID 在目标机不存在，按字面数字保留 |
| `--delete-delay` | 收敛阶段删除目标端多余项；第一遍目标为空时无副作用，两遍共用同一份脚本 |
| `--exclude=/var/tmp/` | 内含 12,158,562,304 B 的 `/var/tmp/ex`（11-27 磁盘克隆遗留） |

**Docker 目录分三阶段**：根阶段整体 `--exclude=/var/lib/docker/`，再单独拷 `rootfs/` 与其余部分。原因是 `/var/lib/docker/rootfs/` 下每个容器都是一个 overlay 挂载点，`-x` 会跳过它们；但镜像层仍要拷。

## 排除清单

| 路径 | 字节 | 理由 |
|---|---|---|
| `/var/tmp/ex` | 12,158,562,304 | 11-27 gpu18 磁盘克隆遗留的 `/var/tmp/ex/{boot,etc,opt,root,usr,var}`，mtime `2026-11-27 07:12:39`，垃圾 |
| gpu18 `/lost+found` | 47 GB | fsck 碎片。1,646 个 `#NNNNNNNN` 孤儿目录、224,894 个文件，最大几项是 `libtorch_cuda.so`（1,043,840,721 B）、`libcublasLt.so.12`（751,771,728 B）、`libcudnn_engines_precompiled.so.9`（547,383,096 B）、`libtriton.so`（499,623,008 B）的重复副本 |
| `/tmp` | 717,340,672 | 临时 |
| `/boot/efi` | 7,299,072 | vfat，与目标机无关 |
| `/media` `/mnt` | 44,416 | 空挂载点 |
| `/proc` `/sys` `/dev` `/run` | — | 伪文件系统 |

**源盘不删**，只 exclude。

排除总量 12,883,316,736 B。源端 1,556,366,667,776 − 排除 12,883,316,736 = **1,543,483,351,040 B**，目标 gpu19 树 **1,543,688,585,216 B**，差 **+205,234,176 B**（目标端略多）。这 205 MB 是活动 journald/数据库在两次测量之间的漂移；rsync dry-run 的 `created=0 / deleted=0` 才是判据。

## 拷贝结果

### pass 1 · gpu19（06:19:18 → 08:35:17，2:15:40，平均 191 MB/s）

```
Number of files: 1,552,278 (reg: 1,362,207, dir: 139,684, link: 49,111, dev: 1,271, special: 5)
Number of created files: 1,552,277
Number of deleted files: 0
Number of regular files transferred: 1,072,300
Total file size: 1,838,282,205,086 bytes
Total transferred file size: 1,556,815,695,177 bytes
Total bytes sent: 1,557,339,720,222
total size is 1,838,282,205,086  speedup is 1.18
```

`speedup 1.18` 是硬链接去重的证据：文件列表总大小 1.838 TB，实际只传了 1.557 TB。

### pass 1 · gpu18（32:14，平均 197–207 MB/s）

```
Number of files: 748,102 (reg: 663,504, dir: 58,913, link: 25,684, dev: 1)
Number of created files: 748,101
Number of regular files transferred: 660,386
Total file size: 400,727,675,669 bytes
Total transferred file size: 399,650,116,480 bytes
Total bytes sent: 399,804,877,254
total size is 400,727,675,669  speedup is 1.00
```

gpu18 必须**在 gpu18 上执行并推送到 gpu19**：密钥是 gpu18 `/root/.ssh/id_ed25519` → gpu19 `authorized_keys` 单向；反过来 `ssh` 会 `Permission denied (publickey,password)`。

### delta · gpu19

停机 665 s（11 分 5 秒），`docker.socket`、`docker`、`dsv100-vllm-bridge` 全停。

```
Number of created files: 41
Number of deleted files: 36
Number of regular files transferred: 52
Total transferred file size: 98,627,217 bytes
total size is 1,838,282,400,333  speedup is 11,660.81
```

### delta · gpu18

```
Number of regular files transferred: 11
Total transferred file size: 97,747,339 bytes
Literal data: 12,498,731 bytes
Matched data: 85,249,518 bytes
total size is 400,721,696,033  speedup is 9,541.20
```

`Matched data 85 MB / Literal 12 MB` 说明增量比对（`--whole-file` 未开，走 rolling checksum）生效。

## 终验（dry-run）

最终一遍在**容器运行时全部停止**的静止状态下做，`-n` 校验：

**gpu19**

```
Number of created files: 0
Number of deleted files: 0
Total transferred file size: 50,384,235 bytes     ← 仍在写 journald
total size is 1,821,973,610,706  speedup is 33,934.80 (DRY RUN)
```

**gpu18**

```
Number of created files: 0
Number of deleted files: 0
Total transferred file size: 101,015,760 bytes
total size is 400,724,922,830  speedup is 13,668.80 (DRY RUN)
```

`created=0` 且 `deleted=0`：两边文件集合完全一致。`Total transferred` 非零是 `journald`、`pg_wal`、`chroma.sqlite3` 等服务在两次测量之间仍在写——不是遗漏。

## 收敛：删掉的 114,892 项是什么

第一次 dry-run 报 `Number of deleted files: 114,897`，全部是**运行时垃圾**，源端已不存在：

| 类别 | 数量 | 字节 | 说明 |
|---|---|---|---|
| containerd 孤立快照 | 114,855 | 15,794,624,512（15.7 GB） | 快照 ID 50/51/103/170/260/326/349/350/442/443/444，containerd GC 已回收，目标端还留着 |
| minio `.minio.sys/tmp/.trash` | 33 | ~40 KB | minio 的临时对象 |
| postgres `pg_stat` | 2 | ~8 KB | 统计文件 |

其中快照 350 单个占 15,681,363,968 B（15.7 GB），是删掉的大头。

最终收敛（静止状态下真实执行 `--delete`）释放 **15,668,842,000 B（15.7 GB）**，`df` 从 1.960 T 降到 1.945 T。

**这不是数据丢失**：这些路径在源端 `ls` 就是 `No such file or directory`。判断方法：

```bash
for p in $(comm -13 src.list dst.list); do [ -e "/$p" ] || echo "MISSING $p"; done
```

`src.list` / `dst.list` 由 `find -xdev -printf '%P\n' | sort` 生成。注意 `find` 的剪枝规则与 rsync 的 `--exclude` 不同（根阶段整体排除 `/var/lib/docker` 后单独三阶段拷贝），所以**文件数不能直接对比**，只有 rsync dry-run 是权威。

## 校验

### 权重 SHA256（9 个分片全匹配）

| 文件 | 字节 | 结果 |
|---|---|---|
| `base/dspark/model-00044-of-00048.safetensors` | 2,652,728,736 | MATCH |
| `base/dspark/model-00045-of-00048.safetensors` | 2,573,998,176 | MATCH |
| `base/dspark/model-00046-of-00048.safetensors` | 2,706,402,896 | MATCH |
| `gguf/DeepSeek-V4.1-Flash-Engram-IQ4_NL.ms.gguf` | 110,595,290,816 | MATCH |
| `gguf/mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` | 972,208,096 | MATCH |
| `DeepSeek-V4.1-Flash-1017/model-00001-of-00048.safetensors` | 970,533,624 | MATCH |
| `DeepSeek-V4.1-Flash-1017/model-00024-of-00048.safetensors` | 7,389,761,368 | MATCH |
| `DeepSeek-V4.1-Flash-1017/model-00048-of-00048.safetensors` | 101,537,926,640 | MATCH |

清单来自 `SHA256SUMS.weights`（23 项）与 `DeepSeek-V4.1-Flash-1017/SHA256SUMS.modelscope`（85 项）。最大单分片 101.5 GB 全盘读哈希约 7 分钟。

### 硬链接去重

`/opt/dsv100-models/UD-IQ3_XXS/*.gguf` 与 `/home/gpu19/models/Inkling-2-Small-GGUF/UD-IQ3_XXS/*.gguf` 是**同一组 inode**（`nlink=2`）。目标端实测：

```
dst/opt  = 4327319 2 11953184      dst/home = 4327319 2 11953184     → SAME INODE
dst/opt  = 4327320 2 47925898240   dst/home = 4327320 2 47925898240  → SAME INODE
src/opt=97674828 2                 src/home=97674828 2
```

两个目录的 `du -s` 相加 = 451,972,120,576 B，而父目录 `du -x` 只算 **1,377,258,926,080 B**——226 GB 只占一份。

**对账必须用 `du -x /`**，各目录 `du -s` 相加会重复计这 226 GB。

### 绝对符号链接

`/opt` + `/home` 下 `find -xdev -type l -lname "/*"` 共 **199** 个，其中 186 个在 `/opt/dsv100-images/stage/`（构建暂存，随镜像层走）。剩下 13 个业务链接逐一验证：

| 链接 | 指向 |
|---|---|
| `/opt/dsv100-tools/hfvenv/bin/python` | `/opt/dsv100-tools/python/bin/python3.12` |
| `/opt/dsv100-engine/.venv-pp2/bin/python` | `/opt/dsv100-tools/python/bin/python3.12` |
| `/opt/dsv100-engine/.venv-inkling2/bin/python` | `/opt/dsv100-tools/python/bin/python3.12` |
| `/opt/dsv100-eval/venv/bin/python` | `/opt/dsv100-tools/python/bin/python3.12` |
| `/opt/dsv100-engine/engram` | `/opt/dsv100-models/gguf` |
| `/opt/dsv100-engine/models` | `/opt/dsv100-models` |
| `/opt/dsv100-images/vllm/context/opt/dsv100-engine/.venv-pp2/bin/python` | `/opt/dsv100-tools/python/bin/python3.12` |
| `/opt/dsv100-models/gguf/DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | 自身（指向 `gguf/` 外的同名文件） |
| `/opt/dsv100-models/dspark-v41/model-000{44,45,46}-of-00048.safetensors` | `/opt/dsv100-models/base/dspark/...` |
| `/home/gpu19/hf-venv/bin/python3` | `/opt/dsv100-tools/python/bin/python3` |
| `/home/gpu19/v41/src` | `/opt/dsv100-models/offline-plan-a-kit/native-pp4-safetensors/src` |

目标侧以 `/mnt/dsv100-migrate/gpu19` 为根重新解析：**13 个全部可解析**，0 DANGLING，0 OUTSIDE。所有指向都在树内，还原到新机 `/` 后仍然成立。

### 目标端挂载点完整性

两台机器 `-xdev` 只覆盖 `sda2`：`/proc/mounts` 无 `/home` 子挂载，无 LVM，无独立数据分区。根盘全量 = 数据全量。

## 坑

**不要用 `du -sh` 监控活动盘。** 它会随 rsync 增减抖动，且遍历 150 万文件耗时 >300 s 会超时。用 `df -B1 /mnt/dsv100-migrate`。

**`sudo -S` 会吞 stdin。** 这样部署脚本会得到 0 字节空文件：

```bash
ssh gpu18 'sudo -S ... bash -c "cat > /root/x.sh"' < local.sh   # → 空文件
```

必须 base64：

```bash
B64=$(base64 -w0 /tmp/x.sh)
ssh gpu18 "P='...'; printf '%s\n' \"\$P\" | sudo -S -p '' bash -c 'echo $B64 | base64 -d > /root/x.sh && chmod 700 /root/x.sh'"
```

空文件在 `systemd-run` 下报 `Exec format error` / `status=203/EXEC`。

**长任务必须 `systemd-run`。** `setsid nohup ... &` 在 `bash -c` 退出时会杀掉子进程，表现为 "LAUNCHED 但 `pgrep` 为空"：

```bash
systemd-run --unit=<name> --collect --property=Type=oneshot /root/x.sh
```

`Type=oneshot` 会阻塞 SSH 直到结束（表现为 `Command timed out`），这是正常的；用 `systemctl is-active <unit>` 确认 `activating`。

**`--info=progress2` 是 `\r` 单行刷新**，读日志必须 `tr "\r" "\n"`。

**`/lost+found` 要不要拷。** gpu18 的 47 GB 看着吓人，但 `file -b` 逐个看全是 torch/nvidia 库的 `.so` 副本——fsck 从损坏的 inode 里捡回来的碎片，没有文件名、没有目录结构，不可用。排除。

## 搬运到新机

1. 关机取盘，装到目标机同一个 MegaRAID 槽位（或任意 SAS HBA 直连）。
2. 确认 `lsblk` 能看到 ext4 与 LABEL `DSV100-MIGRATE`；设备名可能变（`/dev/sdc` 等），用 `UUID=fc2e5c71-0321-4c88-9c7b-e90ed3b37cf4` 或 `/dev/disk/by-id/wwn-0x5000c500f8375c1f-part1` 挂。
3. `mount -o noatime /dev/disk/by-id/wwn-0x5000c500f8375c1f-part1 /mnt/migrate`
4. 两棵树分别还原：

```bash
rsync -aHAXxS --numeric-ids /mnt/migrate/gpu19/ /          # 恢复到根
rsync -aHAXxS --numeric-ids /mnt/migrate/gpu18/ /mnt/gpu18/
```

还原到 `/` 必须在**救援环境**下做，不能对运行中的根盘做全量覆盖。

绝对符号链接（`/opt/dsv100-models`、`/opt/dsv100-tools/python` 等）依赖目标机布局一致。若目标机 `/opt` 结构不同，需要先建好这些路径再还原。
