% if progress:
> 审计进度：${progress}

% endif
已审计 **${len(files_audited)}** 个已下载文件：

% for path in files_audited:
- `${path}`
% endfor
% if not findings:

未发现提权风险。
% else:

风险发现：**${len(findings)}** 项（${summary}）

% for severity, finding in groups:
${'##'} [${severity.upper()}] ${finding.get('title') or finding.get('type', 'issue')} — `${finding.get('file', '?')}`

- **配置**：`${finding.get('config', '')}`
- **规则**：`${finding.get('rule', '')}`
- **属主**：${finding.get('owner', '')}
- **权限**：${finding.get('permission', '')}
- **属性**：${finding.get('attrs', '')}
- **漏洞点**：${finding.get('vulnerability') or finding.get('issue', '')}
- **影响**：${finding.get('impact', '')}
% if finding.get('code_snippet'):

**定位片段**：
```
${finding.get('code_snippet')}
```
% endif

**POC**：
```bash
${finding.get('poc', '')}
```

% endfor
% endif
