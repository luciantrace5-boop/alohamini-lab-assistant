#!/usr/bin/env python3
"""拟合 ID2 工作区全局前向响应候选模型，供离线验证使用。

模型输入为 [ID2, ID3, ID4, Goal小步变化]，特征使用串联臂段累积角的
sin/cos 展开，输出为 ID2 实测角变化。它不会被 gravity_compensation.py
自动加载，也不解除运行时的上下文安全检查。
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np

def rows(path: Path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def xy(records):
    q2 = np.radians(np.array([float(r['initial_actual_shoulder_lift_deg']) for r in records]))
    q3 = np.radians(np.array([float(r['initial_actual_elbow_flex_deg']) for r in records]))
    q4 = np.radians(np.array([float(r['initial_actual_wrist_flex_deg']) for r in records]))
    d = np.array([float(r['command_delta_goal_deg']) for r in records])
    # 机械臂各段的重力力臂由累积俯仰角决定；乘以命令变化以预测局部响应。
    basis = np.column_stack((
        np.ones_like(d), np.sin(q2), np.cos(q2),
        np.sin(q2 + q3), np.cos(q2 + q3),
        np.sin(q2 + q3 + q4), np.cos(q2 + q3 + q4),
    ))
    return basis * d[:, None], np.array([float(r['actual_delta_deg']) for r in records])

def solve(X, y, ridge):
    regularizer = ridge * np.eye(X.shape[1])
    return np.linalg.solve(X.T @ X + regularizer, X.T @ y)

def cv(records, ridge):
    pose_ids = sorted({int(r['pose_index']) for r in records})
    results = []
    for held in pose_ids:
        train = [r for r in records if int(r['pose_index']) != held]
        test = [r for r in records if int(r['pose_index']) == held]
        if not train or not test:
            continue
        X, y = xy(train); w = solve(X, y, ridge)
        Xt, yt = xy(test); error = np.abs(Xt @ w - yt)
        results.append({'held_out_pose': held, 'samples': len(test),
                        'mae_deg': float(error.mean()),
                        'p90_abs_error_deg': float(np.percentile(error, 90))})
    return results

def main():
    p = argparse.ArgumentParser(description='拟合 ID2 重力工作区全局三角响应候选模型')
    p.add_argument('csv', type=Path)
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--ridge', type=float, default=0.03)
    a = p.parse_args()
    source = a.csv.expanduser().resolve()
    data = rows(source)
    if len(data) < 60:
        raise RuntimeError('样本不足60条，无法进行工作区模型验证')
    X, y = xy(data)
    weights = solve(X, y, a.ridge)
    output = (a.output or source.with_name(source.stem + '_global_candidate.npz')).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = cv(data, a.ridge)
    np.savez(output, version=np.array(1), format=np.array('experimental_global_trig_forward'),
             feature_names=np.array(['delta_goal', 'delta_goal*sin(q2)', 'delta_goal*cos(q2)',
                'delta_goal*sin(q2+q3)', 'delta_goal*cos(q2+q3)',
                'delta_goal*sin(q2+q3+q4)', 'delta_goal*cos(q2+q3+q4)']),
             coefficients=weights, ridge=np.array(a.ridge))
    metadata = {'version': 1, 'format': 'experimental_global_trig_forward',
                'source_csv': str(source), 'samples': len(data), 'ridge': a.ridge,
                'runtime_installation': 'not installed; offline validation candidate only',
                'leave_one_pose_out': report}
    output.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('全局候选模型:', output)
    for r in report:
        print('留出姿态{held_out_pose}: MAE={mae_deg:.3f}°, P90={p90_abs_error_deg:.3f}°'.format(**r))

if __name__ == '__main__':
    main()
