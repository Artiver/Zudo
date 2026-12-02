% if progress:
> 分析进度：${progress}

% endif
按 sudoers 文件整理的提权路径、提权脚本与执行命令（LLM 解析），共 **${len(files_analyzed)}** 个文件：

% for path in files_analyzed:
${'###'} `${path}`
% if not per_file.get(path):
- （无授权规则或分析失败）
% endif
% for item in per_file.get(path) or []:
- 规则：`${item.get('rule') or '（规则文本缺失）'}`
  - 提权路径：${item.get('escalation_path') or '?'}
  - 执行命令：`${item.get('command') or '?'}`
% if item['script_path']:
  - 脚本路径：`${item['script_path']}`
% if item['target'] != item['script_path']:
    - （符号链接，实际路径为 `${item['target']}`）
% endif
% if item['target'] in metadata:
% for line in metadata[item['target']].splitlines():
    - ${line}
% endfor
% elif item['target'] in dropped:
    - （${dropped[item['target']]}）
% else:
    - （远程主机上不存在或元信息不可用）
% endif
% else:
  - 脚本路径：（无，命令不是单个具体文件）
% endif

% endfor
% endfor

经 read_file_metadata 确认存在并进入下一阶段的脚本路径：**${len(script_paths)}**
% for path in script_paths:
- `${path}`
% endfor
% if dropped:

${'##'} 校验时移除的路径

% for path, reason in sorted(dropped.items()):
- `${path}` — ${reason}
% endfor
% endif
