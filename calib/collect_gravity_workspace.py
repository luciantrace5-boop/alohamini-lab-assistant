#!/usr/bin/env python3
"""生成并执行左臂观察工作区的 ID2 重力/回差补采计划。

默认计划不是 5x4x4 的完整笛卡尔积，而是 20 个均衡代表姿态：五个
ID2 高度各配四种 ID3/ID4 组合；四个 ID3 和四个 ID4 档位均各出现五次。
--collect 才会启动已有的交互式采集器。每次姿态转换仍需人工扶臂、确认，
程序只扫描 ID2 的小步 Goal 变化；不会自动摆动 ID1/ID3/ID4。

拟合产物均为候选模型，不会覆盖运行时
gravity_identification/shoulder_lift_compensation_model.npz。
"""
from __future__ import annotations
import argparse
import csv
from collections import Counter
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'gravity_identification'
DEFAULT_PLAN = DATA_DIR / 'left_observation_workspace_plan.json'

# 每行 [ID2, ID3, ID4]，角度单位为度。20行覆盖用户指定的观察工作区。
POSES = [
    [20, -45, -90], [20, -20, -60], [20,   0, -30], [20,  15,   0],
    [45, -20, -30], [45,   0,   0], [45,  15, -90], [45, -45, -60],
    [70,   0, -90], [70,  15, -60], [70, -45, -30], [70, -20,   0],
    [95,  15, -30], [95, -45,   0], [95, -20, -90], [95,   0, -60],
    # ID2 校准上限为 +108.66°，因此“约110°”使用留有1.66°余量的 +107°。
    [107, -45, -60], [107, -20, -30], [107,   0,   0], [107,  15, -90],
]

def plan_document():
    return {
        'version': 1,
        'purpose': 'left_camera_observation_workspace_gravity_identification',
        'units': 'deg',
        'coverage_note': '20 representative poses; highest ID2 bin is +107 deg because calibrated upper limit is +108.66 deg; not the 80-pose full cartesian product.',
        'poses': [
            {'id2_deg': q2, 'id3_deg': q3, 'id4_deg': q4}
            for q2, q3, q4 in POSES
        ],
    }

def write_plan(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan_document(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def main() -> int:
    parser = argparse.ArgumentParser(description='左臂观察工作区重力数据补采与候选模型拟合')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--show', action='store_true', help='只显示/写入采集姿态计划，不连接硬件')
    parser.add_argument('--collect', action='store_true', help='进入人工确认的真实采集流程')
    parser.add_argument('--max-poses', type=int, default=None, help='只采前 N 个代表姿态，用于分批进行')
    parser.add_argument('--output', type=Path, default=None, help='采集 CSV 路径')
    parser.add_argument('--resume-csv', type=Path, default=None, help='从已有 CSV 的完整姿态后续采，并保留原文件')
    parser.add_argument('--baseline-offsets', default='-3,3')
    parser.add_argument('--deltas', default='1,3')
    parser.add_argument('--pose-tolerance-deg', type=float, default=7.0)
    parser.add_argument('--skip-fit', action='store_true')
    args = parser.parse_args()
    if args.max_poses is not None and not 1 <= args.max_poses <= len(POSES):
        parser.error('--max-poses 必须在 1 到 20')
    if args.resume_csv and args.max_poses is not None:
        parser.error('--resume-csv 不能与 --max-poses 同时使用')

    resume_csv = args.resume_csv.expanduser().resolve() if args.resume_csv else None
    resume_start = 0
    existing_rows = []
    if resume_csv:
        if not resume_csv.exists():
            parser.error(f'续采文件不存在: {resume_csv}')
        with resume_csv.open(newline='', encoding='utf-8-sig') as handle:
            existing_rows = list(csv.DictReader(handle))
        expected = len(set(float(x) for x in args.baseline_offsets.split(','))) * len(set(float(x) for x in args.deltas.split(','))) * 2
        counts = Counter(int(row['pose_index']) for row in existing_rows)
        while counts.get(resume_start, 0) >= expected:
            resume_start += 1
        if any(index > resume_start for index in counts):
            parser.error('续采 CSV 的姿态编号不连续，拒绝自动合并')
        if resume_start >= len(POSES):
            print('已有 CSV 已含全部20个姿态，无需续采。')
            return 0
        print(f'续采: 保留 {len(existing_rows)} 条既有样本，从计划姿态 {resume_start + 1}/20 继续。')

    plan = args.plan.expanduser().resolve()
    write_plan(plan)
    doc = plan_document()
    if resume_csv:
        doc['poses'] = doc['poses'][resume_start:]
        plan = plan.with_name(plan.stem + f'_remaining_from_{resume_start + 1}.json')
        plan.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    elif args.max_poses is not None:
        doc['poses'] = doc['poses'][:args.max_poses]
        plan = plan.with_name(plan.stem + f'_first_{args.max_poses}.json')
        plan.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'已写入计划: {plan}')
    print('姿态数:', len(doc['poses']))
    for i, pose in enumerate(doc['poses'], 1):
        print(f'  {i:02d}: ID2={pose["id2_deg"]:+.0f}°, ID3={pose["id3_deg"]:+.0f}°, ID4={pose["id4_deg"]:+.0f}°')
    if not args.collect:
        print('未使用 --collect：没有连接或驱动任何硬件。')
        return 0

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if resume_csv:
        output = resume_csv.with_name(resume_csv.stem + f'_resume_part_{stamp}.csv')
    else:
        output = args.output or DATA_DIR / f'shoulder_lift_observation_workspace_{stamp}.csv'
    output = output.expanduser().resolve()
    command = [
        sys.executable, str(ROOT / 'identify_gravity_mapping.py'),
        '--mode', 'factorial', '--pose-plan', str(plan), '--auto-position',
        '--pose-index-offset', str(resume_start),
        f'--baseline-offsets={args.baseline_offsets}', f'--deltas={args.deltas}',
        '--pose-tolerance-deg', str(args.pose_tolerance_deg), '--output', str(output),
    ]
    print('将启动交互式采集器。它会在每个姿态检查 ID2/ID3/ID4 实测角度，')
    print('并在每个姿态前要求人工确认路径；确认后自动以受限小步定位 ID2/ID3/ID4。')
    completed = subprocess.run(command)
    if completed.returncode:
        return completed.returncode
    if resume_csv:
        combined = resume_csv.with_name(resume_csv.stem + '_resumed_combined.csv')
        all_rows = existing_rows
        with output.open(newline='', encoding='utf-8-sig') as handle:
            new_rows = list(csv.DictReader(handle))
        # 使用原 CSV 表头写出合并文件；原始中断文件与本次分段文件均保留。
        with resume_csv.open(newline='', encoding='utf-8-sig') as handle:
            names = csv.DictReader(handle).fieldnames
        with combined.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=names)
            writer.writeheader(); writer.writerows(all_rows); writer.writerows(new_rows)
        print(f'已合并续采数据: {combined} ({len(all_rows) + len(new_rows)} 条)')
        output = combined
    if args.skip_fit:
        return 0
    with output.open(newline='', encoding='utf-8-sig') as handle:
        sample_count = sum(1 for _ in csv.DictReader(handle))
    candidate = output.with_name(output.stem + '_local_candidate.npz')
    global_candidate = output.with_name(output.stem + '_global_candidate.npz')
    if sample_count >= 30:
        subprocess.run([sys.executable, str(ROOT / 'fit_gravity_compensation.py'), str(output), '--output', str(candidate)], check=True)
        print('候选局部曲线模型:', candidate)
    else:
        print(f'当前只有 {sample_count} 条样本，少于局部模型所需的30条，暂不拟合。')
    if sample_count >= 60:
        subprocess.run([sys.executable, str(ROOT / 'fit_gravity_workspace_model.py'), str(output), '--output', str(global_candidate)], check=True)
        print('候选全局三角回归模型:', global_candidate)
    else:
        print(f'当前只有 {sample_count} 条样本，少于全局模型所需的60条；继续下一批后可再拟合。')
    print('候选模型均未安装到运行时控制器；请先看 JSON 的交叉验证报告。')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
