import os
import json
import argparse
from collections import defaultdict

def load_periods(file_path):
    """加载时段数据并按时间正序排列"""
    with open(file_path, 'r', encoding='utf-8') as f:
        periods = json.load(f)
    return sorted(periods, key=lambda x: x["start_period"])

def get_version_sequence(periods):
    """生成按时间正序的版本序列（每个时段的版本列表）"""
    version_sequence = []
    for period in periods:
        versions = []
        for ver, cnt in period["version_combinations"].items():
            versions.extend([ver] * cnt)
        version_sequence.append({
            "start_period": period["start_period"],
            "end_period": period["end_period"],
            "versions": versions
        })
    return version_sequence

def track_fingerprint_history(version_sequence, target_versions):
    """
    追踪目标版本指纹的完整历史轨迹（包含版本变化）
    返回: {版本指纹: [{start, end, version}, ...]}
    """
    # 初始化目标指纹的历史记录
    fingerprint_history = {ver: [] for ver in target_versions}
    # 记录每个指纹在最后时段的前序版本（用于倒推）
    prev_versions = {ver: None for ver in target_versions}
    
    # 从最后一个时段开始倒推
    for i in reversed(range(len(version_sequence))):
        current = version_sequence[i]
        current_versions = current["versions"].copy()
        current_start = current["start_period"]
        current_end = current["end_period"]
        
        # 为每个目标指纹查找当前时段的版本（优先与下一时段保持一致）
        for ver in target_versions:
            # 下一时段的版本（已确定的前序版本）
            next_version = prev_versions[ver]
            
            if next_version is not None and next_version in current_versions:
                # 找到与下一时段一致的版本，记录当前时段
                fingerprint_history[ver].append({
                    "start_period": current_start,
                    "end_period": current_end,
                    "version_combination": next_version
                })
                current_versions.remove(next_version)
            elif i == len(version_sequence) - 1:
                # 最后一个时段，直接使用目标版本
                fingerprint_history[ver].append({
                    "start_period": current_start,
                    "end_period": current_end,
                    "version_combination": ver
                })
                prev_versions[ver] = ver
                current_versions.remove(ver)
            else:
                # 未找到匹配版本，使用当前时段的第一个可用版本
                if current_versions:
                    assigned_version = current_versions.pop(0)
                    fingerprint_history[ver].append({
                        "start_period": current_start,
                        "end_period": current_end,
                        "version_combination": assigned_version
                    })
                    prev_versions[ver] = assigned_version
    
    # 将历史按时间正序排列（早→晚）
    for ver in fingerprint_history:
        fingerprint_history[ver].reverse()
    
    return fingerprint_history

def map_to_institutions(fingerprint_history, final_mapping):
    """将指纹历史映射到机构，保持历史轨迹不变"""
    institution_logs = {}
    for inst, target_ver in final_mapping.items():
        # 获取该机构对应的指纹历史
        history = fingerprint_history.get(target_ver, [])
        if not history:
            institution_logs[inst] = []
            continue
        
        # 生成版本变化日志（记录真实变化）
        logs = []
        prev_version = None
        for period in history:
            current_version = period["version_combination"]
            if current_version != prev_version:
                logs.append({
                    "start_period": period["start_period"],
                    "end_period": period["end_period"],
                    "version_combination": current_version,
                    "change_type": "initial" if prev_version is None else "updated"
                })
                prev_version = current_version
            else:
                # 版本相同，合并时段
                logs[-1]["end_period"] = period["end_period"]
        
        institution_logs[inst] = logs
    return institution_logs

def save_results(logs, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(logs, f, ensure_ascii=False, indent=2)
    print(f"结果已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="分析版本变化历史")
    parser.add_argument("--input_file", type=str, required=True, 
                        help="输入JSON文件路径")
    parser.add_argument("--output_file", type=str, required=True, 
                        help="输出JSON文件路径")
    
    args = parser.parse_args()
    
    # 最后时段的机构-版本映射（可交换US1/US3验证）
    final_mapping = {
        "US1": "1.9.0:0.4.9.5",  # 交换后
        "US2": "1.9.0:0.4.8.22",
        "US3": "2.1.0+30.gd8241968:0.4.8.13"
    }
    target_versions = list(final_mapping.values())
    
    # 加载并处理数据
    periods = load_periods(args.input_file)
    print(f"加载了 {len(periods)} 个时段的数据")
    if not periods:
        print("无数据可处理")
        return
    
    # 验证最后时段是否包含目标版本
    final_period_versions = set(periods[-1]["version_combinations"].keys())
    if not set(target_versions).issubset(final_period_versions):
        missing = set(target_versions) - final_period_versions
        raise ValueError(f"最后时段缺少必要版本: {missing}")
    
    # 生成版本序列并追踪指纹历史
    version_sequence = get_version_sequence(periods)
    fingerprint_history = track_fingerprint_history(version_sequence, target_versions)
    
    # 映射到机构
    institution_logs = map_to_institutions(fingerprint_history, final_mapping)
    
    # 保存并打印结果
    save_results(institution_logs, args.output_file)
    for inst, logs in institution_logs.items():
        if logs:
            print(f"\n{inst}:")
            print(f"  首次出现: {logs[0]['start_period']}")
            print(f"  最后时段: {logs[-1]['end_period']}")
            print(f"  最后版本: {logs[-1]['version_combination']}")
            print(f"  版本变化次数: {len(logs)-1}")

if __name__ == "__main__":
    main()