% if progress:
> 判定进度：${progress}

% endif
已判定 **${len(files_judged)}** 个文件的风险发现：**${len(findings)}** 项（${summary}）。

% for path, file_findings in groups:
${'##'} `${path}`

% for finding in file_findings:
- **[${verdict_labels[verdict_of(finding)]}]** ${finding.get('title') or finding.get('issue', '发现项')}
  - **判定**：${verdict_labels[verdict_of(finding)]}；原级别：${finding.get('severity', '?')} → 判定后级别：${severity_of(finding)}
  - **理由**：${judge_of(finding).get('reasoning', '')}
% if chain_tree(judge_of(finding).get('call_chain')):
  - **调用链**：
    ```
${indent(chain_tree(judge_of(finding).get('call_chain')))}
    ```
% elif judge_of(finding).get('call_chain'):
  - **调用链**：${judge_of(finding).get('call_chain')}
% endif
% if judge_of(finding).get('preconditions'):
  - **前置条件**：
% for precondition in judge_of(finding)['preconditions']:
    - ${precondition}
% endfor
% endif
% if judge_of(finding).get('evidence'):
  - **取证**：
% for item in judge_of(finding)['evidence']:
    - ${item}
% endfor
% endif
% if finding.get('poc'):
  - **POC**：
    ```bash
${indent(finding['poc'])}
    ```
% endif

% endfor
% endfor
