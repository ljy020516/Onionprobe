import json
import os
from collections import defaultdict

def adjust_us_count(input_file, output_file):
    """
    将us_count大于3的条目修正为3，并按规则调整version_combinations
    调整规则：优先减少数量最多的版本组合，直到总数量=3
    """
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        periods = json.load(f)
    
    adjusted_periods = []
    modified_count = 0  # 记录被修改的条目数量
    
    for period in periods:
        us_count = period.get("us_count", 0)
        
        # 仅处理us_count > 3的情况
        if us_count <= 3:
            adjusted_periods.append(period)
            continue
        
        # 需要修正：计算超出的数量
        excess = us_count - 3
        modified_count += 1
        
        # 提取版本组合并按数量排序（从多到少）
        versions = period["version_combinations"]
        # 转换为列表：[(版本, 数量), ...]，按数量降序排序
        version_list = sorted(versions.items(), key=lambda x: (-x[1], x[0]))
        
        # 调整数量：从最多的开始减，直到excess为0
        adjusted_versions = defaultdict(int)
        for ver, cnt in version_list:
            adjusted_versions[ver] = cnt
            # 如果当前版本数量 > 0且还有超出需要处理
            while excess > 0 and adjusted_versions[ver] > 0:
                adjusted_versions[ver] -= 1
                excess -= 1
                if adjusted_versions[ver] == 0:
                    break  # 数量为0时停止减少该版本
        
        # 过滤掉数量为0的版本
        filtered_versions = {k: v for k, v in adjusted_versions.items() if v > 0}
        
        # 构建修正后的条目
        adjusted_period = {
            "start_period": period["start_period"],
            "end_period": period["end_period"],
            "us_count": 3,  # 修正为3
            "version_combinations": filtered_versions,
            "duration_hours": period["duration_hours"]
        }
        adjusted_periods.append(adjusted_period)
    
    # 保存修正后的结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(adjusted_periods, f, ensure_ascii=False, indent=2)
    
    print(f"修正完成！共处理 {modified_count} 个us_count>3的条目")
    print(f"修正后文件已保存至：{output_file}")

if __name__ == "__main__":
    # 输入文件路径（原始数据）
    input_path = r"D:\paper\darknet\dataset\us_version_combinations_summary.json"
    # 输出文件路径（修正后的数据）
    output_path = r"D:\paper\darknet\dataset\us_version_combinations_summary_adjusted.json"
    
    # 执行修正
    adjust_us_count(input_path, output_path)