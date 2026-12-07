# zudo

通过 SSH 采集目标主机的 sudoers 配置及其引用的脚本，用 OpenAI Agent 审计其中的提权（privilege escalation）风险，并在真实主机上逐项验证发现是否可触发。

## 工作流程

管道共 5 个阶段，阶段 1、3 是确定性的（不调用大模型），阶段 2、4、5 由 Agent 驱动：

| 阶段 | 名称 | 做什么 | 产物 |
|---|---|---|---|
| 1 | Discovery | 从 `/etc/sudoers` 和 `/etc/sudoers.d` 出发，解析 `#include` / `#includedir` / `@include` / `@includedir` 指令递归下载全部 sudoers 配置 | `agent1.json` / `agent1.md` |
| 2 | Analyze | 每份配置一个 Agent（不带工具），逐条规则提取提权路径、提权脚本与执行命令（见下表）；随后在远端用 `read_file_metadata` 确认脚本存在（解析符号链接、剔除目录） | `agent2.json` / `agent2.md` |
| 3 | Download | 以 root 把目标脚本镜像到 `/tmp/zudo/<原路径>`，一次 scp 拉回本地，随后清理远端暂存目录 | `agent3.json` / `agent3.md` |
| 4 | Audit | 每个下载的 `*.sh` / `*.py` 脚本一个 Agent，结合引用它的 sudoers 规则（含提权路径与执行命令）和文件元数据分析提权风险，输出结构化发现（含 POC）；脚本引用的其他文件（如被 source 的文件）由 Agent 按需用 `download_file` 按原路径下载到 `zudo/`，之后所有 Agent 都读这一份本地副本 | `agent4.json` / `agent4.md` / `audit_report.json` |
| 5 | Judge | 每个有发现的文件一个 Agent，用只读工具在真实主机上验证 POC 的前置条件和调用链，给出 `confirmed` / `refuted` / `uncertain` 判定 | `agent5.json` / `agent5.md` / `judge_report.json` |

每次运行结束还会写一份汇总 `manifest.json`（下载文件清单及 SHA-256、全部发现、错误、各阶段 Token 用量）。

### 阶段 2 的提权项

阶段 2 对每条被授权的命令输出一个提权项（`agent2.json` 的 `escalations` 数组）。例如规则 `user ALL=(root) NOPASSWD: /bin/bash /opt/a/b.sh *` 解读为：

| 字段 | 含义 | 示例 |
|---|---|---|
| `escalation_path` | 提权路径：授权用户 -> 目标身份（别名已展开，省略括号时目标为 root） | `user -> root` |
| `script_path` | 提权脚本：该命令实际执行、决定其行为的文件。命令是「解释器 + 脚本」时取脚本本身而不是解释器；命令不是单个具体文件（`ALL`、通配符、目录规格等）时为空字符串 | `/opt/a/b.sh` |
| `command` | 执行命令：授权用户实际敲入的命令，去掉 `NOPASSWD:` 标签与通配符 | `sudo /bin/bash /opt/a/b.sh` |

每个提权项还带有 `rule`（原样的规则文本）和 `config`（所在的 sudoers 文件）两个溯源字段；`script_path` 非空且在远端确认存在的脚本进入阶段 3 下载，并连同其提权项一起作为阶段 4、5 的提示词上下文。

### Token 用量统计

阶段 2、4、5 每一次大模型请求返回的 `usage` 都会被累加，并写入该阶段的 JSON：

- 阶段 2 / 4 / 5 的 `agent{n}.json`，以及 `audit_report.json` / `judge_report.json`，都带有 `usage` 对象：阶段合计（`api_calls`、`prompt_tokens`、`completion_tokens`、`total_tokens`、`cached_tokens`、`reasoning_tokens`）和按 Agent 的明细 `agents`。
- `manifest.json` 的 `usage` 汇总各阶段合计（`phases`，键为阶段号）与总计（`total`），不含按 Agent 的明细。
- `agent{n}.md` 头部会多一行「Token 用量」，数字与 JSON 一致；运行结束的控制台也会打印 `Tokens: analyze=… audit=… judge=…; total=…`。

几点说明：

| 字段 / 情况 | 含义 |
|---|---|
| `cached_tokens` / `reasoning_tokens` | 分别是 `prompt_tokens` / `completion_tokens` 的子集（缓存命中、推理消耗），接口未报告时为 0 |
| `api_calls_without_usage` | 未返回用量的请求数；大于 0 时各合计只是下限 |
| Agent 中途失败 | 失败前已完成请求的用量照常计入 |
| 续跑（`-s N`） | 被跳过的阶段从输出目录里已有的 `agent{n}.json` 读回用量，并在 `manifest.json` 中标记 `restored: true`；旧版本的产物没有 `usage`，该阶段不出现在汇总里 |

所有对话请求均以流式（SSE）发送，并携带 `stream_options: {"include_usage": true}`，让接口在最后一个 chunk 中返回用量。文本和工具调用参数会先聚合为完整响应，再由 Agent 继续，因此不会执行参数只到达了一部分的工具调用。如果网关不支持 `include_usage`，响应可能没有 `usage`，会计入 `api_calls_without_usage`。

阶段 1、3 不调用大模型，其产物中没有 `usage`。

## 安装

需要 Python ≥ 3.13 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
cp .env.example .env   # 填入 OPENAI_API_KEY 等
```

## 使用

```bash
# 全流程：以 admin 登录，用 root 密码执行特权命令
uv run zudo -i 192.168.1.100 -u admin -p password --root-name root --root-pass root -d ./sudo_backup

# 通过 SOCKS5 代理连接
uv run zudo -i 192.168.1.100 -u admin -p password --proxy-ip 10.1.1.1 --proxy-port 8181 -d ./sudo_backup

# 只重跑审计阶段（完全本地，不需要 SSH）
uv run zudo -d ./sudo_backup -s 4
```

### 参数

| 参数 | 说明 |
|---|---|
| `-i, --ip` / `-u, --username` / `-p, --password` | SSH 登录信息（`-s 4` 以外必填） |
| `-P, --port` | SSH 端口，默认 22 |
| `--proxy-ip` / `--proxy-port` / `--proxy-user` / `--proxy-pass` | SOCKS5 代理（ip 与 port 必须同时给出） |
| `--root-name` / `--root-pass` | 用于 `su` 切换的 root 凭据；登录用户本身是 root 时可省略 |
| `-d, --dest` | 本地输出目录（必填） |
| `-s, --start-phase` | 从哪个阶段开始，见下表 |
| `-v, --verbose` | 输出 DEBUG 日志 |

### 断点续跑

`-s N` 会跳过之前的阶段，并从输出目录里已有的 `agent{n}.json` 恢复它们的结果：

| `-s` | 运行的阶段 | 是否需要 SSH |
|---|---|---|
| 1（默认） | 1 → 5 全部 | 是 |
| 2 / 3 | 从指定阶段跑到 5（`-s 2` 会重新调用大模型分析全部 sudoers 文件） | 是 |
| 4 | **仅审计**（Judge 需要访问真实主机，故不运行） | 否 |
| 5 | 仅判定（从 `agent4.json` 读取审计发现） | 是 |

### 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `OPENAI_API_KEY` | — | 必填 |
| `OPENAI_BASE_URL` | OpenAI 官方 | 兼容 OpenAI 接口的服务地址 |
| `OPENAI_MODEL` | `gpt-4o` | 模型名 |
| `MAX_API_CONCURRENCY` | 1 | 同一时刻向大模型接口发起的请求上限 |
| `AGENT_CONCURRENCY` | 1 | 并行工作的 Agent 数上限；也是每批落盘的批大小 |
| `MAX_ITERATIONS` | 30 | 单个 Agent 的最大「思考 → 调工具」轮数 |
| `MAX_TOOL_OUTPUT` | 20000 | 单次工具调用返回给模型的字符数上限，超出部分被截断 |
| `MAX_DOWNLOAD_BYTES` | 33554432（32 MiB） | `download_file` 可下载的单个文件大小上限（字节），超过则拒绝下载 |
| `ZUDO_SSH_KEEPALIVE_INTERVAL` / `ZUDO_SSH_KEEPALIVE_COUNT_MAX` | 30 / 3 | SSH keepalive 参数 |
| `ZUDO_SSH_RECONNECT_ATTEMPTS` | 3 | 连接断开后的重连次数；重连成功会自动重试一次失败的操作 |

### 检查 API 是否可用

`check` 用同一套 `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL` 配置，通过流式请求向模型发送一条最小的对话请求（不带工具、不限制 Token，和阶段 2 的请求一样，同样忽略系统代理），完整接收回复后输出耗时、模型回复和 Token 用量：

```bash
uv run check                       # 退出码 0 表示模型正常响应，1 表示失败，130 表示被 Ctrl+C 中断
uv run check --timeout 120         # 等待回复的秒数，默认 60
uv run check -p "你用的是哪个模型"  # 发送自定义 prompt 而不是默认的那条
```

请求失败时退出码为 1，并给出原因和排查提示：密钥无效（401）、无权使用该模型（403）、地址或模型名不存在（404）、额度用尽或被限流（429）、超时、无法连接等。响应里没有消息内容也算失败。默认 prompt 要求模型只回复 `OK`：超过 200 字符的回复会被截断，模型有回复但没有原样返回 `OK` 时只输出警告，仍视为通过。使用 `-p` 自定义 prompt 时，回复完整输出、不做 `OK` 检查；空的 prompt 会被拒绝。按 Ctrl+C 中断时，正在等待的请求会被取消并关闭连接，只输出一行警告，退出码为 130（`zudo` 命令中断时相同，已落盘的阶段结果可用于 `-s N` 续跑）。

## 项目结构

```
src/zudo/
├── cli.py                 # 命令行：参数解析、建立 SSH 连接、输出最终摘要；check 入口
├── config.py              # AgentConfig（环境变量）与 load_prompts（YAML）
├── prompts/prompts.yaml   # analyze_sudoers / audit_script / judge 三个 Agent 的 system / user 提示词
├── ssh.py                 # AsyncSSH：密码登录、SOCKS5 代理、su 提权、scp、断线重连
├── mirror.py              # 远程路径的校验与规范化，及其本地镜像路径（<输出目录>/zudo/<远程路径>）
├── llm/                   # 与大模型相关的一切
│   ├── client.py          #   AsyncOpenAI 客户端（忽略系统代理）
│   ├── streaming.py       #   流式 chat-completions 请求与 chunk 聚合（文本、工具调用、usage）
│   ├── health.py          #   接口检查：向模型发一条最小请求，归类失败原因
│   ├── runner.py          #   AgentRunner：通用的 tool-calling 对话循环
│   ├── usage.py           #   TokenUsage / UsageLedger：按阶段、按 Agent 累加 Token 用量
│   ├── tools.py           #   暴露给 Agent 的工具 schema 与执行
│   └── extract.py         #   从回复中宽松提取 JSON
├── pipeline/              # 五阶段编排
│   ├── orchestrator.py    #   SudoCollectionPipeline：阶段顺序与 -s 续跑逻辑
│   ├── context.py         #   CollectionState / PipelineContext：一次运行的全部状态
│   ├── phase.py           #   Phase / AgentPhase 基类、分批并发 run_batched
│   └── phases/            #   discovery / analyze / download / audit / judge
└── reporting/             # 落盘与渲染
    ├── artifacts.py       #   agent{n}.json/.md、报告、manifest 的读写
    ├── summary.py         #   severity / verdict 的统计与排序
    ├── render.py          #   Markdown 渲染（数据装配在这里，版式在模板里）
    └── templates/*.mako
```

依赖方向：`cli → pipeline → {llm, reporting, ssh, config, mirror}`，`reporting` 不在运行时依赖 `pipeline`。

## 开发

```bash
uv run ruff check .        # 静态检查
uv run ruff format .       # 格式化
uv run pytest              # 单元测试（不依赖网络和 SSH）
```

Agent 的提示词在 `src/zudo/prompts/prompts.yaml`，报告版式在 `src/zudo/reporting/templates/`，修改后无需改动 Python 代码。

## 安全说明

- 除 `download_file` 外，工具只暴露只读能力（`read_file` / `read_file_metadata` / `list_dir` / `namei` / `read_local_file`），提示词中明确禁止任何写操作。远端写入仅限暂存目录，且都在下载后立即删除：阶段 3 的 `/tmp/zudo`，以及 `download_file` 在登录用户无权读取文件时创建的随机私有目录 `/tmp/zudo.XXXXXXXX`（权限 0700，属主改为登录用户）。登录用户本来就能读取的文件直接 scp，不会在远端留下任何内容。若进程在暂存之后被强制终止，远端可能残留一个这样的目录。
- root 密码通过 `su` 的标准输入传递，不会出现在远端主机的 `ps` 输出和审计日志中。
- SSH 连接使用 `known_hosts=None`（不校验主机密钥），适合内网临时主机；在不可信网络中请自行评估中间人风险。
- 本工具仅可用于获得授权的主机。
