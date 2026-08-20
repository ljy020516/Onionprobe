import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import re
import sys
import argparse
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm

def parse_time_from_path(file_path):
    """从文件路径提取时间（格式：2024-02-23-18-00-00）"""
    time_match = re.search(r'(\d{4}-\d{2}-\d{2}-\d{2}-\d{2}-\d{2})', file_path)
    if time_match:
        try:
            return datetime.strptime(time_match.group(1), "%Y-%m-%d-%H-%M-%S")
        except ValueError:
            return None
    return None

def main():
    # 创建参数解析器
    parser = argparse.ArgumentParser(description='生成中继时间序列特征')
    parser.add_argument('--occurrence-file', type=str, 
                      default=os.path.join(BASE_DIR, "feature_attract/relay_first_last_occurrence_2025.txt"),
                      help='中继首次和最后出现时间文件路径')
    parser.add_argument('--output-file', type=str,
                      default=os.path.join(BASE_DIR, "feature_attract/all_relays_time_sequences_2025.txt"),
                      help='输出文件路径')
    parser.add_argument('--base-dir', type=str,
                      default=os.path.join(BASE_DIR, "dataset"),
                      help='数据集基础目录路径')
    
    # 解析命令行参数
    args = parser.parse_args()
    
    # 文件路径配置
    OCCURRENCE_FILE = args.occurrence_file
    OUTPUT_FILE = args.output_file
    BASE_DIR = args.base_dir
    
    # 1. 从relay_first_last_occurrence.txt读取所有中继及其最后出现时间
    print("正在读取中继列表及其最后出现时间...")
    relay_last_time = {}
    with open(OCCURRENCE_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 3:
                continue
            relay_ip, _, last_path = parts[0], parts[1], parts[2]
            last_time = parse_time_from_path(last_path)
            if last_time:  # 直接保留所有有效的中继信息
                relay_last_time[relay_ip] = last_time
    
    print(f"共读取到 {len(relay_last_time)} 个中继及其最后出现时间")
    # 调试：打印中继格式（确认是ip:port还是ip_port）
    if relay_last_time:
        sample_relay = next(iter(relay_last_time.keys()))
        print(f"中继格式示例：{sample_relay}")
    
    # 2. 计算全局时间范围
    print("计算全局时间范围...")
    # 修改为720小时（30天）而不是2160小时
    all_start_times = [last_time - timedelta(hours=719) for last_time in relay_last_time.values()]
    global_start = min(all_start_times)
    global_end = max(relay_last_time.values())
    total_hours = int((global_end - global_start).total_seconds() // 3600) + 1
    print(f"时间范围: {global_start} 到 {global_end}, 共 {total_hours} 小时")
    
    # 3. 构建时间点->中继IP的映射
    print("构建共识文件索引...")
    time_relay_map = defaultdict(set)
    
    # 修正正则表达式：匹配r行的结构（r + 5个字段 + IP + 端口）
    # 字段说明：r 昵称 指纹1 指纹2 日期 时间 IP 端口 ...
    relay_pattern = re.compile(
        r'^r\s+\S+\s+\S+\s+\S+\s+\S+\s+\S+\s+(\S+)\s+(\d+)',
        re.MULTILINE
    )
    
    current_time = global_start
    progress_bar = tqdm(total=total_hours, desc="索引共识文件")
    while current_time <= global_end:
        # 构建文件路径
        year_month = current_time.strftime("%Y-%m")
        day = current_time.strftime("%d")
        time_str = current_time.strftime("%Y-%m-%d-%H-00-00")
        file_path = os.path.join(BASE_DIR, f"consensuses-{year_month}", day, f"{time_str}-consensus")
        
        # 读取文件并解析中继
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    matches = relay_pattern.finditer(content)
                    for match in matches:
                        ip = match.group(1)  # 提取IP（支持IPv4和IPv6）
                        port = match.group(2)  # 提取端口
                        relay_id = f"{ip}_{port}"  # 根据实际中继列表格式调整
                        
                        if relay_id in relay_last_time:  # 检查是否在我们的中继列表中
                            time_relay_map[current_time].add(relay_id)
            
            except Exception as e:
                print(f"读取文件 {file_path} 出错: {e}")
        
        current_time += timedelta(hours=1)
        progress_bar.update(1)
    progress_bar.close()
    
    # 验证是否匹配到中继
    if not time_relay_map:
        print("警告：未匹配到任何中继！请检查正则表达式和中继ID格式是否一致")
    else:
        print(f"成功匹配到 {len(time_relay_map)} 个时间点的中继信息")
    
    # 4. 生成并保存时间序列 (直接生成720长度的序列)
    print(f"生成时间序列并保存到 {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as out_f:
        out_f.write("# 格式：ip_port\t在线时间序列（长度720，0=不在线，1=在线）\n")
        
        for relay_ip, last_time in tqdm(relay_last_time.items(), desc="生成序列"):
            # 修改为720小时的时间窗口
            start_time = last_time - timedelta(hours=719)  # 720个小时包括起始和结束时间点
            online_sequence = []
            
            current = start_time
            while current <= last_time:
                if relay_ip in time_relay_map.get(current, set()):
                    online_sequence.append(1)
                else:
                    online_sequence.append(0)
                current += timedelta(hours=1)
            
            out_f.write(f"{relay_ip}\t{online_sequence}\n")
    
    print("处理完成！")

if __name__ == "__main__":
    main()