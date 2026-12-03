# Agent ${phase} · ${title}

- 生成时间：${generated_at}
- 模型：${model or '无'}
% if usage_line:
- Token 用量：${usage_line}
% endif

${body.strip()}
