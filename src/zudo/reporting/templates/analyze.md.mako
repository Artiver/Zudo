按 sudoers 文件整理的规则及其引用的脚本元信息（pysudoers 解析，无 LLM），共 **${len(per_file)}** 个文件：

% for path in sorted(per_file):
${'###'} `${path}`
% if not per_file.get(path):
- （无规则或解析失败）
% endif
% for entry in per_file.get(path) or []:
规则：`${entry["rule"]}`

% for ref in entry["paths"]:
% if ref in metadata:
- `${ref}`
% for line in metadata[ref].splitlines():
  - ${line}
% endfor
% elif ref in dropped:
- `${ref}`
  - （${dropped[ref]}）
% else:
- `${ref}`
  - （远程主机上不存在或元信息不可用）
% endif
% endfor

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
