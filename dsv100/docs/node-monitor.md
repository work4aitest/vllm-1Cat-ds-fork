# dsv100-monitor — GPU 节点状态与故障后端 API

目标：在每台 GPU 节点上常驻一个**无前端**的采集服务，向集群总控提供稳定的
JSON HTTP 接口。总控负责展示、告警路由和历史存储；本服务只提供**当前快照**
（含速率）和**事件日志**，不建时序库。

- 目标机：`gpu19`（`192.168.3.155`），Debian 13 trixie，8× Tesla V100-SXM2-32GB
- 已部署节点（Debian 13 trixie，8× Tesla V100-SXM2-32GB）：

| 节点 | API | 备注 |
|---|---|---|
| `gpu19` | `http://192.168.3.155:19100` | SMART 物理盘键 `megaraid:6` |
| `gpu18` | `http://172.31.0.2:19100` | IB 地址；可从 `gpu19` 或 172.31.0.0/24 访问，SMART 键 `megaraid:4` |

- 监听：`0.0.0.0:19100`
- 运行时：Python 3.13 标准库，无第三方 Python 依赖
- 唯一外部依赖：`smartmontools 7.4-3`（离线 `.deb` 归档）
- 服务用户：`root`（SMART ioctl 与 `journalctl -k` 需要）
- 代码：`src/node-monitor/`
- unit：`deploy/node-monitor/dsv100-monitor.service`
- 安装：`scripts/install-monitor-offline.sh`
- 状态目录：`/var/lib/dsv100-monitor/`（`events.jsonl`、`state.json`）

## 为什么是 systemd 主机服务而不是容器

采集面全部是主机视角的数据：`/proc/stat`、`/proc/meminfo`、`/proc/diskstats`、
`/sys/class/infiniband`、`nvidia-smi`、`smartctl /dev/bus/0`、`journalctl -k`。
容器化需要 host PID/net、privileged、`/dev` 与 `/sys` 挂载、journal 命名空间，
而且 SMART 经 MegaRAID 的 `-d megaraid,6 /dev/bus/0` 在容器里更容易失效。
单节点单进程 systemd 服务是这里最短、故障面最小的路径。

**unit 刻意不使用 `ProtectSystem=strict` / `ProtectHome` / `PrivateTmp`**：
它们会 remount 或遮蔽宿主机路径，使 `/proc/mounts` 与 `statvfs` 返回沙箱视图，
从而把真实的 `/` 误报成只读、把 `/var/tmp` 误报成独立文件系统。监控服务必须
看到主机真实挂载状态。保留的加固项：`NoNewPrivileges`、
`ProtectKernelTunables`、`ProtectControlGroups`、`RestrictSUIDSGID`。

## 安装（离线可复现）

```bash
# 1) 联网阶段只做一次：下载 smartmontools .deb 并归档源码/部署文件
sudo bash /opt/dsv100-bundle/scripts/install-monitor-offline.sh stage

# 2) 断网可重复执行：dpkg 安装、复制代码、安装 systemd unit、等待健康
sudo bash /opt/dsv100-bundle/scripts/install-monitor-offline.sh install

# 3) 对真实端点做断言
sudo bash /opt/dsv100-bundle/scripts/install-monitor-offline.sh verify
```

`stage` 产出：

```
/opt/dsv100-bundle/
├── packages-monitor/
│   ├── smartmontools_7.4-3_amd64.deb
│   └── SHA256SUMS
├── src/node-monitor/            # 完整源码 + tests
├── deploy/node-monitor/         # unit / config.json / env.example
├── docs/node-monitor.md
└── scripts/install-monitor-offline.sh
```

`install` 会先 `sha256sum -c`，再 `dpkg -i`，然后 `systemctl enable --now`。
首次安装生成 `/etc/dsv100-monitor/config.json` 和 `/etc/dsv100-monitor/env`；
后续升级保留现有配置与状态目录。

`dpkg -i smartmontools` 的 postinst 会启用 `smartd`；安装脚本会执行
`systemctl disable --now smartmontools.service`，由本服务独占 SMART 轮询，
避免两个守护进程重复唤醒同一块盘。需要 smartd 邮件告警时可自行重新启用。

其他命令：

```bash
sudo bash .../install-monitor-offline.sh status
sudo bash .../install-monitor-offline.sh uninstall            # 保留代码/配置/状态
sudo bash .../install-monitor-offline.sh uninstall --purge    # 全部删除
```

迁移到另一台同型号机器：复制上述四个目录到相同路径，执行 `install` + `verify`。
`smartctl` 的版本、SHA256 已记录在 `packages-monitor/SHA256SUMS`。

## 鉴权、CORS 与端口

默认 `api_key` 为空，`/v1/*` 在内网可直接访问。启用鉴权：

```bash
sudo sed -i 's/^#MONITOR_API_KEY=.*/MONITOR_API_KEY=<long-random-token>/' \
  /etc/dsv100-monitor/env
# 或写入 config.json 的 "api_key"
sudo systemctl restart dsv100-monitor
```

启用后 `/v1/*` 接受两种头，`/healthz` 永远开放：

```
X-API-Key: <token>
Authorization: Bearer <token>
```

CORS 默认 `Access-Control-Allow-Origin: *`，预检允许
`X-API-Key, Authorization, Content-Type`。总控前端若与 API 不同源，可直接
`fetch`；若需要收紧，把 `config.json` 的 `cors_origin` 改成具体 origin。

端口 `19100` 与现有服务不冲突（引擎 `18042`，网关 `18100/18200/18300`，
Portainer `9000/9443`，Open WebUI `8080`）。

## 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 采集器存活与新鲜度；starting/stale 返回 503 |
| GET | `/` | JSON 端点索引 |
| GET | `/v1/snapshot` | 一次拿全：system + gpus + network + storage + kernel + faults |
| GET | `/v1/node` | CPU、内存/页缓存、PSI、温度、vmstat |
| GET | `/v1/gpus` | 8 卡利用率、显存、功耗、ECC、retired pages、throttle、NVLink、进程 |
| GET | `/v1/network` | 每网卡速率/错误/丢包，InfiniBand 端口与计数器，TCP 统计 |
| GET | `/v1/storage` | 磁盘 IOPS/吞吐/利用率/延迟、文件系统、MD、SMART |
| GET | `/v1/faults` | 活动故障 + 持久事件环 |
| GET | `/v1/version` | 服务版本与 schema |

所有时间戳为 UTC RFC3339（秒精度）。所有速率是**两次采样之间的平均值**，
首次采样或计数器回绕时为 `null`。值字段使用单位后缀：`_bytes`、`_bytes_s`、
`_pct`、`_celsius`、`_w`、`_mhz`、`_mib`、`_ms`、`_s`。

### `/v1/snapshot`

顶层：

```json
{
  "schema": "dsv100.monitor/v1",
  "node": "gpu19-iims",
  "generated_at": "2026-11-27T14:23:12Z",
  "generated_ts": 1795798992.123,
  "sample_age_s": 1.6,
  "fast_interval_s": 5.0,
  "slow_interval_s": 30.0,
  "system": {"ok": true, "collected_at": "...", "duration_ms": 25.6, "...": "..."},
  "gpus": {"ok": true, "count": 8, "expected_count": 8, "gpus": ["..."]},
  "network": {"ok": true, "interfaces": ["..."], "infiniband": ["..."]},
  "storage": {"ok": true, "disks": ["..."], "filesystems": ["..."], "smart": {"...": "..."}},
  "kernel": {"ok": true, "lines_read": 0, "faults_detected": 0, "cursor_set": false},
  "faults": {"active": ["..."], "counts": {"critical": 2, "warning": 1, "info": 0},
             "latest_event_id": 18, "events_total": 10, "recent": ["..."]}
}
```

每个 section 都有 `ok`、`collected_at`、`duration_ms`。`ok=false` 时附带
`error`；该 section 的旧值不会被清空，`gpus` 还会带 `stale=true` 和
`last_attempt_at`。`/healthz` 的 `sections` 可直接用于总控判断“这台机器的
哪个采集面坏了”。

### `/v1/node`

```json
{
  "schema": "dsv100.monitor/v1",
  "node": "gpu19-iims",
  "generated_at": "...",
  "sample_age_s": 1.2,
  "faults": {"active": ["..."], "counts": {"...": 0}},
  "system": {
    "ok": true,
    "hostname": "gpu19-iims",
    "kernel": "6.12.86+deb13-amd64",
    "arch": "x86_64",
    "boot_time": "2026-11-24T...Z",
    "uptime_s": 250000.0,
    "load": {"1m": 0.09, "5m": 0.10, "15m": 0.22, "runnable": 1, "total_threads": 1234},
    "cpu": {
      "model": "Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz",
      "usage_pct": 0.33, "user_pct": 0.1, "system_pct": 0.2,
      "iowait_pct": 0.0, "steal_pct": 0.0,
      "freq_mhz_avg": 2100, "freq_mhz_min": 1000, "freq_mhz_max": 2100,
      "per_core": [{"core": 0, "usage_pct": 0.0}, {"core": 1, "usage_pct": 0.8}]
    },
    "memory": {
      "total_bytes": 404315324416,
      "free_bytes": 5118000000,
      "available_bytes": 380737409024,
      "used_bytes": 23577915392,
      "used_pct": 5.83,
      "available_pct": 94.17,
      "buffers_bytes": 123456,
      "cached_bytes": 365724176384,
      "sreclaimable_bytes": 9807110144,
      "cache_total_bytes": 375531286528,
      "dirty_bytes": 4096,
      "writeback_bytes": 0,
      "shmem_bytes": 0,
      "slab_bytes": 0,
      "page_tables_bytes": 0,
      "committed_bytes": 0,
      "swap_total_bytes": 0,
      "swap_used_bytes": 0
    },
    "pressure": {
      "cpu": {"some": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 892886877},
              "full": {"avg10": 0.0, "avg60": 0.0, "avg300": 0.0, "total": 0}},
      "memory": {"...": "..."},
      "io": {"...": "..."}
    },
    "vmstat": {
      "oom_kill_total": 0, "oom_kill_delta": 0,
      "major_fault_rate": 0.0,
      "swap_in_bytes_s": 0.0, "swap_out_bytes_s": 0.0,
      "page_in_bytes_s": 0.0, "page_out_bytes_s": 18022.0
    },
    "temperatures": [
      {"chip": "coretemp", "label": "Package id 0", "celsius": 26.0,
       "max_celsius": 86.0, "crit_celsius": 100.0}
    ]
  }
}
```

`cache_total_bytes = Cached + Buffers + SReclaimable`，即页缓存总量。`dirty`/
`writeback` 是回写压力。`Cached` 不含 `SReclaimable`，因此单独给出。CPU
`per_core` 按核编号排序。CPU 使用率按两次 `/proc/stat` 差值计算；首轮为
`null`。

### `/v1/gpus`

`gpus.gpus[]` 每卡字段：

| 字段 | 含义 |
|---|---|
| `index,name,uuid,serial,pci_bus_id,driver_version,pstate` | 身份与状态 |
| `utilization_gpu_pct,utilization_memory_pct` | SM / 显存带宽利用率 |
| `memory_used_mib,memory_total_mib,memory_free_mib,memory_used_pct` | 显存 |
| `temperature_c,memory_temperature_c` | GPU / HBM 温度（不支持时 null） |
| `power_draw_w,power_limit_w` | 功耗（W，浮点） |
| `clocks.graphics_mhz,memory_mhz,sm_mhz,max_graphics_mhz` | 时钟 |
| `ecc.mode` | `Enabled` / `Disabled` |
| `ecc.corrected_aggregate,uncorrected_aggregate` | 驱动生命周期累计 |
| `ecc.corrected_volatile,uncorrected_volatile` | 当前会话（volatile） |
| `retired_pages.pending` | **Yes/No**；Yes 是严重 HBM 故障信号 |
| `remapped_rows.pending/failure` | 行重映射（V100 返回 N/A → 0） |
| `retired_pages.pending` | **Yes/No**；Yes 是严重 HBM 故障信号 |
| `retired_pages.single_bit,double_bit` | 已退休的单/双比特页数（重启后 pending 清零，但计数保留） |
| `throttle.mask/active/throttled/thermal/power` | 降频位图解码；`gpu_idle` 不算 throttled |
| `pcie.link_gen,link_width` | PCIe 链路 |
| `processes[]` | `pid/process_name/used_memory_mib`，按 GPU UUID 归属 |
| `nvlink.links[],errors,ok` | 每链路 GB/s 与 replay/recovery/CRC 错误 |

`gpus.summary`：`avg_utilization_gpu_pct`、`max_temperature_c`、`total_power_w`、
`total_memory_used_mib/total_memory_total_mib`、`throttled_count`、
`uncorrected_ecc_gpus`、`retired_pages_pending_gpus`。

`gpus.nvlink` 是慢周期（默认 30s）缓存；`gpus.count_ok` 直接对比
`expected_count`（默认 8）。`nvidia-smi` 失败时 `gpus.ok=false`、返回上一份
`stale` 数据并带 `error`，活动 GPU 故障不会被错误清除。

### `/v1/network`

`interfaces[]`：`name, mac, state, speed_mbps, mtu, driver, virtual,
default_route, ipv4[], ipv6[]`，以及 `rx/tx` 的
`bytes_total, bytes_s, packets_total, packets_s, errors_total, errors_s,
drops_total, drops_s`。`virtual=true` 的 `lo/docker*/veth*/br-*` 不参与链路告警。

`infiniband[]`：`device, port, state, phys_state, rate, link_layer`，
`rx_bytes_total/tx_bytes_total`（IB 数据计数器 ×4 字节），`rates` 中含
`port_rcv_bytes_s/port_xmit_bytes_s` 与各错误计数器速率；`errors` 是
`port_rcv_errors, symbol_error, link_downed, ...` 的累计值。

`tcp`：`retrans_segs_total/s, in_errs_total, out_rsts_total,
listen_overflows_total, listen_drops_total, timeouts_total, abort_on_memory_total`。

### `/v1/storage`

`disks[]`：`name, virtual, read_iops, write_iops, read_bytes_s, write_bytes_s,
util_pct, await_ms, read_await_ms, write_await_ms, inflight, *_total`。
`/proc/diskstats` 的 sector 固定按 512 B 换算。

`filesystems[]`：`device, mountpoint, fstype, readonly, total_bytes, used_bytes,
available_bytes, used_pct, inode_total, inode_used, inode_used_pct`。
同一 `(device, fstype)` 的 bind mount 会去重，避免 systemd/容器挂载重复计数。

`md`：`arrays[]`（`name, level, state, members, active, total, degraded,
sysfs_degraded, sync_action, mismatch_cnt`）与 `degraded` 汇总。

`smart`：

```json
{
  "ok": true,
  "checked_at": "...",
  "error": null,
  "devices": [
    {"key": "megaraid:6", "device": "/dev/bus/0", "type": "megaraid,6"},
    {"key": "sda", "device": "/dev/sda", "type": "scsi"}
  ],
  "disks": {
    "megaraid:6": {
      "ok": true, "passed": true, "failing": false, "smart_support": true,
      "model": "LENOVO ST1800MM0129", "serial": "...", "protocol": "SCSI",
      "capacity_bytes": 1800360124416, "rotation_rate": 10500,
      "temperature_c": 26, "power_on_hours": 170,
      "scsi_uncorrected_errors": 0, "grown_defects": 0,
      "scsi": {"read": {"total_uncorrected_errors": 0, "...": "..."}},
      "attributes": {}, "pending_sectors": null
    }
  }
}
```

SMART 设备由 `smartctl --scan-open` 自动发现。gpu19 的 `sda` 是 **MegaRAID
逻辑盘**，直接查 `/dev/sda` 会得到 `smart_support.available=false`；实际物理盘
通过 `-d megaraid,6 /dev/bus/0` 读取，因此 SMART 键是 `megaraid:6` 而非 `sda`。
`devices` 保留扫描结果，`disks` 只保留真正返回 SMART 数据的设备。SMART 每
60s 采样一次；`standby` 盘使用 `-n standby`，不会唤醒。

### `/v1/faults`

```json
{
  "active": [
    {"key": "gpu:ecc_uncorrected:GPU-...", "severity": "critical",
     "source": "ecc", "code": "GPU_ECC_UNCORRECTED",
     "message": "GPU2 uncorrected ECC errors: 1",
     "details": {"gpu": 2, "uuid": "GPU-...", "value": 1},
     "first_seen": "...", "last_seen": "...", "count": 12, "event_id": 9}
  ],
  "counts": {"critical": 2, "warning": 1, "info": 0},
  "events": [
    {"id": 18, "ts": "...", "severity": "critical", "source": "gpu",
     "code": "GPU_RETIRED_PAGES_PENDING", "message": "...", "details": {"...": "..."}}
  ],
  "latest_event_id": 18,
  "next_since": 19
}
```

查询参数：

- `since=<id>`：只返回 `id >= since` 的事件，升序。用于总控增量拉取。
- 省略 `since`：返回最近 `limit` 条事件（仍是升序）。
- `limit=1..1000`，默认 100。
- `severity=critical|warning|info`。

轮询建议：

```text
cursor = 0
loop:
  GET /v1/faults?since=<cursor>&limit=200
  cursor = next_since
```

`active` 是当前条件的实时集合（进程内计算，持久化到 `state.json`）；
`events` 是离散事件环（`events.jsonl`，默认 1000 条，文件 5 MB 轮转）。
事件去重冷却默认 300s；条件恢复会追加一条 `<CODE>_CLEARED` 的 `info` 事件。
重启后 `active` 会从 `state.json` 恢复；若条件已消失，会补发恢复事件。

## 故障码

### GPU / ECC

| code | 级别 | 触发 |
|---|---|---|
| `GPU_ECC_UNCORRECTED` | critical | volatile 或 aggregate 的 uncorrected ECC > 0 |
| `GPU_ECC_CORRECTED` | warning | corrected ECC > 0，且随计数增加更新 |
| `GPU_RETIRED_PAGES_PENDING` | critical | `retired_pages.pending=Yes` |
| `GPU_REMAPPED_ROWS` | warning | remapped rows pending/failure > 0 |
| `GPU_RETIRED_PAGES_DOUBLE` | warning | 已退休的 double-bit 页数 > 0（HBM 历史缺陷，重启后仍保留） |
| `GPU_TEMPERATURE` | warning/critical | ≥80 / ≥90 °C（可配） |
| `GPU_MEMORY` | warning/critical | 显存 ≥97% / ≥99.5% |
| `GPU_THERMAL_THROTTLE` | warning | throttle 位含 SW/HW thermal |
| `GPU_POWER_THROTTLE` | warning | SW power cap / HW slowdown / power brake |
| `GPU_NVLINK_ERRORS` | warning | 任一 NVLink replay/recovery/CRC 累计 > 0 |
| `GPU_COUNT_MISMATCH` | critical/warning | 实际卡数少于/多于 `expected_gpu_count` |

内核日志：

| code | 级别 | 触发 |
|---|---|---|
| `GPU_XID` | critical/warning | `NVRM: Xid (PCI:...): N`；48/63/64/79/94/95/119/140/154 等 critical |
| `GPU_XID` | critical/warning | `NVRM: Xid (PCI:...): N`；48/63/64/79/94/95/119/140/154/171 等 critical |
| `GPU_FALLEN_OFF_BUS` | critical | `GPU ... has fallen off the bus` |
| `GPU_NOT_RESPONDING` | critical | `RmInitAdapter failed` / `GPU ... not responding` |
| `GPU_ECC_KERNEL` | critical | NVRM 的 uncorrected/DBE ECC 日志 |
| `MACHINE_CHECK` | critical/warning | MCE / EDAC；corrected 为 warning |
| `PCIE_AER_UNCORRECTED` | critical | AER Uncorrected |
| `PCIE_AER_CORRECTED` | warning | AER Corrected |

### 存储 / 文件系统

| code | 级别 | 触发 |
|---|---|---|
| `DISK_IO_ERROR` | critical | `I/O error`、`Medium Error`、`Unrecovered read error` |
| `DISK_ATA_ERROR` | warning | ATA failed command / hard reset |
| `FILESYSTEM_ERROR` | critical | ext4/xfs/btrfs error/corrupt/remount |
| `MD_ERROR` | critical | md/raid degraded/failed |
| `NVME_ERROR` | warning | NVMe I/O timeout/error/reset |
| `FILESYSTEM_USAGE` | warning/critical | 使用率 ≥85% / ≥95% |
| `FILESYSTEM_INODES` | warning | inode ≥90% |
| `ROOT_READONLY` | critical | `/` 以只读挂载 |
| `MD_DEGRADED` | critical | MD 阵列降级 |
| `SMART_HEALTH_FAILED` | critical | `smart_status.passed=false` 或 smartctl exit bit 8 |
| `SMART_UNAVAILABLE` | warning | `smart.ok=false`（smartctl 缺失、无 SMART 设备、控制器不支持） |
| `SMART_PENDING_SECTORS` | warning | Current_Pending_Sector > 0 |
| `SMART_REALLOCATED_SECTORS` | warning | Reallocated_Sector_Ct > 0 |
| `SMART_OFFLINE_UNCORRECTABLE` | warning | Offline_Uncorrectable > 0 |
| `SMART_CRC_ERRORS` | warning | UDMA CRC > 0 |
| `SMART_REPORTED_UNCORRECT` | warning | Reported_Uncorrect > 0 |
| `SMART_UNCORRECTED` | warning | SCSI total_uncorrected_errors > 0 |
| `SMART_GROWN_DEFECTS` | warning | SCSI grown defect list > 0 |
| `DISK_TEMPERATURE` | warning/critical | ≥50 / ≥60 °C |
| `NVME_WEAR` | warning | NVMe percentage_used ≥90% |
| `NVME_MEDIA_ERRORS` | warning | NVMe media_errors 增加 |

### 系统 / 网络 / 采集器

| code | 级别 | 触发 |
|---|---|---|
| `MEMORY_AVAILABLE` | warning/critical | MemAvailable ≤10% / ≤5% |
| `PSI_CPU` / `PSI_IO` | warning | some avg60 ≥50 |
| `PSI_MEMORY` | warning | full avg60 ≥20 |
| `CPU_TEMPERATURE` | warning/critical | coretemp/package ≥85 / ≥95 °C |
| `OOM_KILL` | critical | OOM killer 或 `oom_kill` 计数增加 |
| `THERMAL_EVENT` | warning/critical | 内核温度阈值事件 |
| `KERNEL_STALL` | warning | soft lockup / RCU stall |
| `POWER_SUPPLY` | warning | PSU 失败日志 |
| `NIC_LINK_DOWN` | warning/critical | 物理网卡 down；默认路由网卡为 critical |
| `NIC_LINK_DOWN` | warning/critical | 物理网卡 down；默认路由网卡为 critical；恢复时发 `NIC_LINK_DOWN_CLEARED` |
| `NIC_ERRORS` / `NIC_DROPS` | warning | rx/tx 错误/丢包计数增加 |
| `IB_LINK_DOWN` / `IB_LINK_UP` | warning/info | IB 端口 ACTIVE↔DOWN |
| `IB_ERRORS` | warning | symbol_error/link_downed/rcv_errors 等增加 |
| `IB_LINK_DOWN` | warning | IB 端口 ACTIVE→DOWN；恢复时发 `IB_LINK_DOWN_CLEARED` |
| `COLLECTOR_UNAVAILABLE` | warning | 同一 section 连续 3 次 `ok=false` |

所有阈值在 `/etc/dsv100-monitor/config.json` 的 `thresholds` 中可改，改完
`systemctl restart dsv100-monitor`。采样周期、事件冷却、事件环大小、期望
GPU 数、磁盘白名单也在同一文件。`journal_backfill_minutes` 控制首次启动
回填窗口，`journal_max_lines` 控制单次最多读取的 journal 行数（大窗口回填
时需要同步调大，例如 gpu18 用 3600 分钟 + 50000 行来捕获历史 Xid）。

## 总控接入示例

一次性快照：

```bash
curl -sS http://192.168.3.155:19100/v1/snapshot | jq .
```

只取 GPU 与故障：

```bash
curl -sS 'http://192.168.3.155:19100/v1/gpus' | jq '.gpus.summary, .faults.active'
curl -sS 'http://192.168.3.155:19100/v1/faults?since=0&limit=200' | jq .
```

带鉴权：

```bash
curl -sS -H "X-API-Key: $TOKEN" http://192.168.3.155:19100/v1/snapshot
```

前端轮询（同源/跨源均可）：

```js
const r = await fetch("http://gpu19:19100/v1/snapshot", {
  headers: token ? {"X-API-Key": token} : {},
});
const snap = await r.json();
const gpus = snap.gpus.gpus;
const critical = snap.faults.counts.critical;
```

事件增量：

```js
let since = 0;
setInterval(async () => {
  const r = await fetch(`http://gpu19:19100/v1/faults?since=${since}&limit=200`);
  const d = await r.json();
  for (const ev of d.events) handle(ev);
  since = d.next_since;
}, 5000);
```

## 运行与排障

```bash
systemctl status dsv100-monitor --no-pager
sudo journalctl -u dsv100-monitor -f   # gpu19 用户不在 adm/systemd-journal 组
curl -sS http://127.0.0.1:19100/healthz | jq .
ss -lntp | grep 19100
```

- `healthz` 为 503 `starting`：采样线程尚未产出第一份快照；安装脚本会等待。
- `healthz` 为 503 `stale`：超过 `max(30s, 3×fast_interval)` 没有新快照。
- `healthz` 为 `degraded`：至少一个 section `ok=false`，具体看 `sections`。
  节点有 GPU2 ECC 故障时 health 仍是 `ok`——health 表示**监控器自身**健康，
  节点故障看 `faults`。
- `gpus.error` 含 `not found: nvidia-smi`：驱动/工具缺失。
- `storage.smart.ok=false`：看 `storage.smart.error`；gpu19 常见原因是只查了
  `/dev/sda` 而不是 `-d megaraid,6 /dev/bus/0`，本服务已自动扫描。
- `events.jsonl` 损坏/需要清空：停服务，删除 `/var/lib/dsv100-monitor/*`，
  启动；会重新产生当前活动故障事件。
- 修改配置后必须重启；没有 SIGHUP 重载。

## 离线验证记录（gpu19，2026-11-27）

```
$ bash /opt/dsv100-bundle/scripts/install-monitor-offline.sh verify
health status : ok
age_s         : 1.0
gpus          : 8 expected 8
smart disks   : megaraid:6
block devices : sda
filesystems   : /, /boot/efi
active faults : {'critical': 2, 'warning': 1, 'info': 0}
active faults : {'critical': 2, 'warning': 2, 'info': 0}
  - critical GPU_ECC_UNCORRECTED: GPU2 uncorrected ECC errors: 1
  - critical GPU_RETIRED_PAGES_PENDING: GPU2 has retired pages pending
  - warning  GPU_ECC_CORRECTED: GPU2 corrected ECC errors: 1
  - warning  GPU_RETIRED_PAGES_DOUBLE: GPU2 has 10 retired double-bit page(s)
VERIFY OK
```

实测值（节选）：

- 8× V100，`summary.avg_utilization_gpu_pct=0.0`，`total_power_w≈327`。
- GPU2：`ecc.corrected_volatile=1`、`ecc.uncorrected_volatile=1`、
  `retired_pages.pending=true`；已退休 **10 个 double-bit 页**；总控应把 GPU2 标红。
- 内存：`MemTotal≈404 GB`，`MemAvailable≈381 GB`，页缓存
  `cache_total_bytes≈376 GB`。
- 网卡：`enp142s0f1` 1 Gb/s，默认路由；`ibp183s0f0` 100 Gb/s ACTIVE。
- IB：`link_downed=3` 为历史累计，启动不告警；只有增量才发事件。
- 磁盘：`sda` 经 MegaRAID；SMART 物理盘 `megaraid:6`
  （LENOVO ST1800MM0129，10500 rpm，26 °C，passed）。
- 重启服务后 `latest_event_id` 不增加、`active` 从 `state.json` 恢复，
  证明事件不重复。

### gpu18（2026-11-27）

gpu18 是第二个部署节点（32 核、8× V100、SMART 物理盘 `megaraid:4`）。
该节点有正在运行的 vLLM TP4（GPU0-3）与 llama-server（GPU7），监控全程只读。
为了把历史 Xid 纳入首次事件环，gpu18 的配置使用：

```json
"journal_backfill_minutes": 3600,
"journal_max_lines": 50000
```

`verify` 输出：

```
health status : ok
gpus          : 8 expected 8
smart disks   : megaraid:4
active faults : {'critical': 3, 'warning': 2, 'info': 0}
  - critical GPU_RETIRED_PAGES_PENDING: GPU1 has retired pages pending
  - critical GPU_ECC_UNCORRECTED: GPU5 uncorrected ECC errors: 1
  - critical GPU_RETIRED_PAGES_PENDING: GPU5 has retired pages pending
  - warning  GPU_ECC_CORRECTED: GPU1 corrected ECC errors: 16
  - warning  GPU_ECC_CORRECTED: GPU5 corrected ECC errors: 1
VERIFY OK
```

事件环命中的真实故障（时间戳来自 journal）：

| GPU | PCI | 证据 |
|---|---|---|
| GPU5 | `0000:b4:00` | Xid 48 DBE；Xid 171 HBM uncorrectable；Xid 63 页面退休；Xid 154 GPU reset required（2026-11-25 15:04 UTC） |
| GPU1 | `0000:8b:00` | Xid 63 动态页面退休（2026-11-27 00:03 UTC），`retired_pages.pending=Yes` |
| GPU5 | `0000:b4:00` | 当前 `uncorrected_volatile=1`、`retired_pages.pending=Yes` |

另外命中 2 条未使用网口 `enp142s0f0` 的 `NIC_LINK_DOWN` 历史事件（warning）。
磁盘 SMART：Micron 5300 480 GB SSD，`passed=true`，25 °C，137 小时，
reallocated/pending/CRC 均为 0，无磁盘故障。

从 gpu19 到 gpu18 的 IB 直连验证：

```bash
ssh gpu19 'curl -sS http://172.31.0.2:19100/healthz'
# {"status":"ok",...,"active_faults":{"critical":3,"warning":2,"info":0}}
```

注意：gpu18 的默认路由为空（管理地址是 IB `172.31.0.2`），因此链路 down
的 active 级别按“非默认路由”为 warning；总控跨 172.31.0.0/24 访问即可。

#### gpu18 重启后（2026-11-27 18:49 UTC）

重启后服务由 systemd 自动拉起（`NRestarts=0`，内存约 36 MB），端口/章节
全部正常。重启使动态页面退休生效，ECC volatile 计数归零：

- 事件 `13-17` 是 5 条 `_CLEARED` 恢复事件；事件 `18` 是 GPU5 的
  `GPU_RETIRED_PAGES_DOUBLE` warning。历史 Xid 事件 `3-7` 保留，未重复。
- 当前 `active`：`critical=0, warning=1`，唯一 warning 是
  `GPU5 has 1 retired double-bit page(s)`。
- 已退休页：GPU1 单比特 1；GPU3 单比特 1；GPU5 单比特 2、双比特 1；
  所有卡 `retired_pages.pending=No`，ECC volatile 全 0。
- 这说明重启完成了 pending 页退休，但 GPU5 的 HBM 双比特缺陷仍然留下
  了永久退休记录；GPU1/GPU3 只有单比特退休。是否重新承载业务应由压力测试决定。
- 重启后 vLLM / llama-server 没有自动拉起（GPU 显存合计仅 28 MiB）；这是
  业务进程的问题，不是监控服务的问题。
- 从 gpu19 访问：`active_faults` 已从 `{critical:3,warning:2}` 变为
  `{critical:0,warning:1}`。

## 已知限制

- **不存时序**：只提供当前快照和事件环。趋势、历史曲线由总控保存。
- **事件环非审计级**：内存 1000 条 + 5 MB JSONL 轮转；需要永久审计请在总控入库。
- **Xid/IO 依赖 journald**：`journalctl -k` 只覆盖当前 journal；journal 轮转后
  旧事件不可回补。启动默认回填 60 分钟。
- **SMART 依赖 smartctl 与控制器**：MegaRAID/HBA 需要 `-d megaraid,N`；本服务
  自动扫描，但直通模式/多路径环境的设备键可能与逻辑盘名不同。
- **GPU 进程列表**只含 compute apps，不含图形进程。
- **NVLink 拓扑**不解析矩阵；只给每卡链路速率与错误计数器。
- **页缓存**是主机 `/proc/meminfo` 口径；不提供 per-GPU L2 缓存命中率
  （V100 驱动不暴露该计数器）。
- **默认无鉴权**：内网使用；跨网/多租户请启用 `MONITOR_API_KEY` 并在总控侧
  限制来源。
- **CORS 默认 `*`**：只影响浏览器读取，不是鉴权；需要收紧就改 `cors_origin`。
