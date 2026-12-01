已下载 **${len(mapping)}** 个文件：

| 远程路径 | 本地路径 |
|---|---|
% for remote in sorted(mapping):
| `${remote}` | `${mapping[remote]}` |
% endfor