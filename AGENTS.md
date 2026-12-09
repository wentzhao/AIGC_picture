# 项目 Agent 指南

- 先查看现有项目和用户要求，选择满足当前目标的最小实现。复用已有代码和依赖，保留用户已有的改动。
- 将 `train/` 视为本地数据输入。代码和验证默认只读访问，数据副本和生成产物存放在输入目录之外。
- 用实际运行或测量验证行为，报告已执行的检查和未验证的边界。

## 按任务加载规则

- 数据接入、检测方案或项目结构变更前，读 [项目概览](.ai_docs/rules/project_overview.md)。
- 实现或修改代码前，读 [代码规则](.ai_docs/rules/code_rules.md)。
- 设计测试或验证改动前，读 [验证规则](.ai_docs/rules/testing_rules.md)。
- 编写或维护项目文档前，读 [文档规则](.ai_docs/rules/docs_rules.md)。
- 操作分支、提交或 PR 前，读 [Git 规则](.ai_docs/rules/git_rules.md)。
- 评审模块职责、依赖或接口变更前，读 [结构评审规则](.ai_docs/rules/code_review_structure_rules.md)。
