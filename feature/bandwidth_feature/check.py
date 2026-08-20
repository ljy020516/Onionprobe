import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import re
import sys
from datetime import datetime
from collections import defaultdict


def parse_time_str(time_str):
    """将时间字符串转换为datetime对象"""
    try:
        return datetime.strptime(time_str, "%Y-%m-%d-%H-%M-%S")
    except Exception as e:
        print(f"时间解析错误 {time_str}：{e}")
        return None


def load_relay_segments(file_path):
    """加载中继数据，严格提取指纹（彻底去除附加描述）"""
    relays = []
    current_relay = None
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            # 匹配中继IP和端口
            relay_match = re.match(r'^中继: (.*)$', line)
            if relay_match:
                if current_relay:
                    relays.append(current_relay)
                current_relay = {
                    "ip_port": relay_match.group(1),
                    "segments": []
                }
                continue
            
            # 跳过无关行
            if line.startswith(("90天共识范围:", "时段-指纹映射")):
                continue
            
            # 关键修正：正则表达式严格提取指纹（只保留冒号后、第一个括号前的内容）
            # 匹配格式："  2023-11-25-20-00-00 至 2024-02-23-16-00-00: 无指纹 （包含20点到16点...）"
            segment_pattern = re.compile(
                r'^\s*'  # 可能的前导空格
                r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})'  # 开始时间
                r'\s+至\s+'  # 分隔符
                r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})'  # 结束时间
                r':\s*'  # 冒号+可能的空格
                r'([^（(]+)'  # 指纹（到第一个括号或行尾为止）
                r'.*$'  # 忽略后续所有内容（包括括号描述）
            )
            segment_match = segment_pattern.match(line)
            
            if segment_match and current_relay:
                start_str, end_str, fp_raw = segment_match.groups()
                # 清洗指纹：去除前后空格，确保纯指纹值
                fp = fp_raw.strip()
                start_dt = parse_time_str(start_str)
                end_dt = parse_time_str(end_str)
                
                if start_dt and end_dt:
                    # 调试：输出提取的指纹，确认是否正确
                    # print(f"调试：第{line_num}行，提取指纹：{fp}（原始：{fp_raw}）")
                    current_relay["segments"].append({
                        "start": start_dt,
                        "end": end_dt,
                        "fp": fp
                    })
    
    if current_relay:
        relays.append(current_relay)
    
    # 统计并验证过滤效果
    total_segments = sum(len(r['segments']) for r in relays)
    valid_segments = sum(len([s for s in r['segments'] if s['fp'] != '无指纹']) for r in relays)
    no_fp_segments = total_segments - valid_segments
    print(f"加载完成：{len(relays)}个中继，{total_segments}个时段")
    print(f"  - 有效指纹时段：{valid_segments}个（非'无指纹'）")
    print(f"  - 无指纹时段：{no_fp_segments}个（已排除）")
    return relays


def has_overlap(seg1, seg2):
    """判断两个时段是否重叠（[start, end)左闭右开）"""
    return seg1["start"] < seg2["end"] and seg2["start"] < seg1["end"]


def calculate_overlap(seg1, seg2):
    """计算重叠区间"""
    overlap_start = max(seg1["start"], seg2["start"])
    overlap_end = min(seg1["end"], seg2["end"])
    return (overlap_start, overlap_end)


def find_common_fingerprint_groups(relays):
    """只比较有效指纹时段（排除所有'无指纹'）"""
    fp_groups = defaultdict(list)
    
    # 1. 仅收集有效指纹时段（严格排除'无指纹'）
    for relay in relays:
        for seg in relay["segments"]:
            # 核心过滤：只有指纹不是'无指纹'才纳入分析
            if seg["fp"] == "无指纹":
                continue
            fp_groups[seg["fp"]].append({
                "relay_ip": relay["ip_port"],
                "segment": seg
            })
    
    # 验证有效指纹分组
    valid_fp_count = len(fp_groups)
    print(f"有效指纹种类：{valid_fp_count}种（不含'无指纹'）")
    for fp, entries in fp_groups.items():
        print(f"  - 指纹{fp}：{len(entries)}个时段（涉及{len(set(e['relay_ip'] for e in entries))}个中继）")
    
    # 计算总任务量
    total_tasks = 0
    for entries in fp_groups.values():
        n = len(entries)
        total_tasks += n * (n - 1) // 2
    
    print(f"\n开始检测（仅有效指纹），总比较任务：{total_tasks:,}次")
    completed_tasks = 0
    last_progress = 0
    
    # 2. 检测重叠时段
    result = defaultdict(list)
    for fp, entries in fp_groups.items():
        n = len(entries)
        if n < 2:
            continue
        
        for i in range(n):
            for j in range(i + 1, n):
                entry1 = entries[i]
                entry2 = entries[j]
                
                if entry1["relay_ip"] == entry2["relay_ip"]:
                    completed_tasks += 1
                    continue
                
                seg1 = entry1["segment"]
                seg2 = entry2["segment"]
                if has_overlap(seg1, seg2):
                    overlap_start, overlap_end = calculate_overlap(seg1, seg2)
                    relay_pair = tuple(sorted([entry1["relay_ip"], entry2["relay_ip"]]))
                    result[fp].append({
                        "relays": relay_pair,
                        "overlap_start": overlap_start,
                        "overlap_end": overlap_end
                    })
                
                # 更新进度
                completed_tasks += 1
                progress = int(completed_tasks / total_tasks * 100)
                if progress % 5 == 0 and progress > last_progress:
                    last_progress = progress
                    sys.stdout.write(f"\r检测进度：{progress}% ({completed_tasks:,}/{total_tasks:,})")
                    sys.stdout.flush()
    
    sys.stdout.write(f"\r检测进度：100% ({total_tasks:,}/{total_tasks:,})\n")
    return result


def format_time(dt):
    """格式化时间字符串"""
    return dt.strftime("%Y-%m-%d-%H-%M-%S")


def save_detection_results(result, output_file):
    """保存结果，无匹配时明确说明"""
    with open(output_file, 'w', encoding='utf-8') as f:
        total_groups = sum(len(v) for v in result.values())
        
        if total_groups == 0:
            # 关键：无结果时明确输出
            f.write("未检测到任何在重合时间段内具有相同有效指纹的中继组\n")
            f.write("所有中继的有效指纹时段均无重叠，或不存在多个中继共享相同有效指纹的情况\n")
        else:
            f.write(f"检测到 {total_groups} 组在重合时间段内具有相同有效指纹的中继组\n\n")
            
            for fp, groups in result.items():
                unique_pairs = defaultdict(list)
                for group in groups:
                    pair = group["relays"]
                    time_key = (format_time(group["overlap_start"]), format_time(group["overlap_end"]))
                    if time_key not in unique_pairs[pair]:
                        unique_pairs[pair].append(time_key)
                
                f.write(f"指纹 {fp} 相关的中继组：\n")
                for (relay1, relay2), time_ranges in unique_pairs.items():
                    f.write(f"  中继对：{relay1} 和 {relay2}\n")
                    for start_str, end_str in time_ranges:
                        f.write(f"  重合时间段：{start_str} 至 {end_str}\n")
                    f.write("\n")
    
    print(f"检测结果已保存至：{output_file}")


def main():
    INPUT_FILE = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/fingerprint/relay_time_fingerprint_mapping_2025_01.txt")
    OUTPUT_FILE = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/fingerprint/overlapping_fingerprint_groups.txt")
    
    # 加载数据（严格过滤无指纹）
    relays = load_relay_segments(INPUT_FILE)
    if not relays:
        print("未加载到任何中继数据，程序退出")
        return
    
    # 检测有效指纹重叠组
    print("\n开始检测有效指纹重叠组...")
    result = find_common_fingerprint_groups(relays)
    
    # 保存结果（处理空结果）
    save_detection_results(result, OUTPUT_FILE)


if __name__ == "__main__":
    main()
