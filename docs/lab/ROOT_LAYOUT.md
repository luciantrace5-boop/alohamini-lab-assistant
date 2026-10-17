# 仓库根目录布局约定

- **核心运行模块**留在根目录：`lab_qa_agent.py`、`lift_*`、`visual_approach.py`、`target_range.py`、`approach_touch.py`、`chassis_*.py`、`test_analytic_ibvs.py` 等（被大量 `import`，勿随意挪走）。
- **标定**：`calib/`；根路径若仍见同名 `.py`，多为兼容 shim。
- **诊断/演示**：`tools/diag/`、`tools/demos/`（根 shim）。
- **脚本入口**：`scripts/`（含 `_pi_*`、对话、部署）。
- **问答技能包**：`lab/`。
- **历史备份**：`backups/`（含根目录 tidy 归档）。
- **安全限位 JSON**：根目录 `left_arm_safe_limits.json`（路径写死，勿挪）。
