# 共用采样器的泵测布置与实采交验

回放目录使用本地合成设备和事件。约定见 [设备资料](protocol.md)，其中说明实体、事件以及如何解释相应的现场观测。

需要 Python 3.11 标准库。运行 `python3 bench.py` 查看设备与观测数量，运行 `python3 -m unittest discover -s tests -v` 核验资料关联、预约、实采核对和本地 HTTP 往返。用 `python3 bench.py --listen 8765` 启动回放台，终止进程即可关停。可用 `--scene` 指定同格式的另一份回放。

## 联调项目（`sampling/`）

车间先提交接线、计划中的观察阶段、每个阶段的最低通道/频率/有效采样长度和预约区间；
项目把它们排成每块板上的采样合同，再用回放里真实返还的触发、生效参数和帧核对这一轮。

| 模块 | 作用 |
| --- | --- |
| `sampling/domain.py` | 读 `devices.json` 与 `policy.json`，给出通道、频点、板卡与相容性口径 |
| `sampling/planning.py` | `Request` → `Plan`：按板预算、共窗、整数倍叠加、改接、推迟 |
| `sampling/evaluation.py` | `Plan` + 实际事件 → `Round`：逐通道判定达标/缺证，并分类为安排/执行/证据 |
| `sampling/replay.py` | 回放台客户端，按游标取事件、发送命令回执 |
| `sampling/cli.py` | `plan` / `audit` / `events` 三个本地命令 |

### 命令行

```sh
python3 -m sampling.cli plan  examples/day1.json        # 只看资料，判断安排能否实现
python3 -m sampling.cli audit examples/day1.json --cycle day-1
python3 -m sampling.cli audit examples/day1.json --cycle day-1 --serve 8765
python3 -m sampling.cli events --serve 8765 --limit 50
```

`audit` 的退出码：0 本轮可交验，3 有观察缺证，2 安排本身不可实现，1 读取/资料错误。
`--json` 输出带 `frames`、`excluded_frames`、`causes`、`remedies` 的结构化结果。

### 布置文件

```json
{
  "wiring": {"reference": "I0", "current": ["I1", "I5"], "vibration": "I3"},
  "observations": ["baseline", "switch", "oscillation"],
  "windows": {"baseline": [0, 800], "switch": [380, 460], "oscillation": [390, 470]},
  "continuity": ["baseline"],
  "triggers": {"switch": 400, "oscillation": 400}
}
```

- `wiring` 的值为数组时表示预留的并联测点，排最前优先；排不下才改用备选。
- `continuity` 里的观察整段不中断，优先占位；其占用的输入不能为高频窗口换挡。
- `triggers` 给出预期的物理触发时刻；有触发点的阶段按 `lead_ms`/`tail_ms` 定合同窗口。

### 判定口径

- **安排**：预约阶段就排不下（接线不支持、区间不够、板卡预算不足、参数不相容）。
- **执行**：设备实际偏离预约（晚切换、改接、实际生效频率/量程/增益不符、错过触发）。
- **证据**：安排可行、执行基本到位，但帧的连续性/覆盖仍不足以达标签（溢出丢帧、窗口没盖全）。
- 同一输入上频率必须相等或成整数倍且慢通道整段落进快通道窗口；量程、增益必须相容。
- 换挡后 `quiet_ms` 内的帧会出数但作废；只有当时实际生效参数与之吻合的帧才算达标帧。
- 每项观察、每条通道独立判定；一项缺证不牵连另一项已达标的部分。
- 已交验轮次（`issue`）保留自己的接线与口径，本轮帧不能补旧缺口；补测会给出确切的通道、阶段与不能合并的理由。
