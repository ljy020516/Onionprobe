import os
import re
from datetime import datetime, timedelta
from collections import defaultdict
from tqdm import tqdm

# 时间格式转换函数
def parse_time(time_str):
    """将"2024-02-23-19-00-00"格式转换为datetime对象"""
    return datetime.strptime(time_str, "%Y-%m-%d-%H-%M-%S")

def parse_time_with_space(time_str):
    """将"2024-11-25 21:48:01"格式转换为datetime对象"""
    return datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")

def time_to_str(dt):
    """将datetime对象转换为字符串（带横线格式）"""
    return dt.strftime("%Y-%m-%d-%H-%M-%S")

def time_to_str_space(dt):
    """将datetime对象转换为字符串（带空格格式）"""
    return dt.strftime("%Y-%m-%d %H:%M:%S")

def read_fingerprint_groups(file_path):
    """
    从指纹文件读取中继组：按相同指纹分组
    返回：{fingerprint: [ip_port1, ip_port2, ...]}, 中继指纹列表（按结束时间排序）
    """
    relay_fingerprints = defaultdict(list)  # ip_port -> [(fp, start_dt, end_dt)]
    pattern = r'([A-F0-9]+)\((\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\)'
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取指纹文件分组"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            ip_port, fp_info = parts
            
            # 解析指纹（支持带时间范围和不带时间范围的格式）
            matches = re.findall(pattern, fp_info)
            if matches:
                for fp, start_str, end_str in matches:
                    try:
                        start_dt = parse_time_with_space(start_str)
                        end_dt = parse_time_with_space(end_str)
                        relay_fingerprints[ip_port].append((fp, start_dt, end_dt))
                    except:
                        continue
            else:
                # 无时间范围的指纹（默认始终有效，用极小/极大时间表示）
                fp = fp_info.strip()
                start_dt = datetime.min
                end_dt = datetime.max
                relay_fingerprints[ip_port].append((fp, start_dt, end_dt))
    
    # 关键优化：对每个中继的指纹列表按结束时间排序（便于后续查找最近前序指纹）
    for ip_port in relay_fingerprints:
        # 按结束时间升序排序（最近的前序指纹会在后面）
        relay_fingerprints[ip_port].sort(key=lambda x: x[2])
    
    # 构建反向映射：指纹 → 中继列表（去重）
    fingerprint_groups = defaultdict(list)
    for ip_port, fp_list in relay_fingerprints.items():
        # 取该中继的最新指纹作为代表（用于初始分组）
        latest_fp = fp_list[-1][0] if fp_list else None
        if latest_fp and ip_port not in fingerprint_groups[latest_fp]:
            fingerprint_groups[latest_fp].append(ip_port)
    
    # 过滤出至少包含2个中继的组
    valid_groups = {
        fp: ips for fp, ips in fingerprint_groups.items() 
        if len(ips) >= 2
    }
    print(f"按指纹分组完成，共得到 {len(valid_groups)} 个有效组（每组至少2个中继）")
    return valid_groups, relay_fingerprints

def get_valid_fingerprint(fp_list, dt):
    """
    查找时间点dt对应的有效指纹：
    1. 优先返回dt在[start_dt, end_dt]范围内的指纹
    2. 若没有，则返回dt之前最近的指纹（end_dt <= dt且最大的end_dt）
    （按需求：确保存在有效指纹）
    """
    # 先找范围内的指纹
    for fp, start_dt, end_dt in fp_list:
        if start_dt <= dt <= end_dt:
            return fp
    
    # 若没有范围内的，找dt之前最近的指纹（end_dt <= dt的最大end_dt）
    candidate_fps = [(fp, end_dt) for fp, _, end_dt in fp_list if end_dt <= dt]
    if candidate_fps:
        # 按end_dt降序排序，取第一个（最近的）
        candidate_fps.sort(key=lambda x: x[1], reverse=True)
        return candidate_fps[0][0]
    
    # 理论上不会走到这里（按需求每个时刻都有指纹），保险返回最后一个指纹
    return fp_list[-1][0]

def read_online_sequences(file_path):
    """读取中继在线序列，返回ip_port到序列的映射（1=在线）"""
    sequences = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取在线序列"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            ip_port, seq_str = parts
            try:
                seq = eval(seq_str)
                if isinstance(seq, list) and all(isinstance(x, int) for x in seq):
                    sequences[ip_port] = seq
            except:
                continue
    return sequences

def read_last_online(file_path):
    """读取中继最后在线时间，返回ip_port到datetime对象的映射"""
    last_online = {}
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) == 2:
                ip_port, time_str = parts
                try:
                    last_online[ip_port] = parse_time(time_str)
                except:
                    continue  # 跳过格式错误的时间
    return last_online

def get_time_index_map(last_online_time, seq_length):
    """生成时间序列的"实际时间→索引"映射（按小时采样）"""
    time_map = {}
    for idx in range(seq_length):
        hours_before = (seq_length - 1) - idx  # 往前推的小时数
        dt = last_online_time - timedelta(hours=hours_before)
        time_map[dt] = idx
    return time_map

def find_partial_common_online_times(relay_list, online_sequences, last_online_data):
    """
    查找组中存在至少2个中继同时在线的时间点
    返回：{datetime: [在线的中继列表], ...}
    """
    # 过滤掉没有在线序列或最后在线时间的中继
    valid_relays = [
        ip for ip in relay_list 
        if ip in online_sequences and ip in last_online_data
    ]
    if len(valid_relays) < 2:
        return {}  # 有效中继不足2个，无法组成对子
    
    # 生成每个中继的时间-索引映射，并记录该时间点是否在线
    relay_time_status = {}  # ip -> {datetime: 是否在线(1/0)}
    all_times = set()       # 收集所有中继的时间点
    
    for ip in valid_relays:
        seq = online_sequences[ip]
        last_time = last_online_data[ip]
        time_map = get_time_index_map(last_time, len(seq))
        
        # 记录每个时间点的在线状态
        time_status = {}
        for dt, idx in time_map.items():
            time_status[dt] = (seq[idx] == 1)  # True=在线，False=不在线
            all_times.add(dt)
        
        relay_time_status[ip] = time_status
    
    # 检查每个时间点有多少中继在线
    time_online_relays = defaultdict(list)
    for dt in all_times:
        online_ips = []
        for ip in valid_relays:
            # 检查该中继在该时间点是否存在且在线
            if dt in relay_time_status[ip] and relay_time_status[ip][dt]:
                online_ips.append(ip)
        
        # 只保留至少2个中继在线的时间点
        if len(online_ips) >= 2:
            time_online_relays[dt] = online_ips
    
    return time_online_relays

def verify_fingerprint_for_online_relays(online_ips, dt, relay_fingerprints):
    """
    验证指定时间点在线的中继的指纹：
    1. 对每个中继，用get_valid_fingerprint获取dt对应的指纹
    2. 检查所有在线中继的指纹是否相同
    """
    fingerprints = []
    for ip in online_ips:
        # 获取该中继在dt时刻的有效指纹（确保存在）
        fp_list = relay_fingerprints.get(ip, [])
        valid_fp = get_valid_fingerprint(fp_list, dt)
        fingerprints.append(valid_fp)
    
    # 检查所有在线中继的指纹是否相同
    if all(fp == fingerprints[0] for fp in fingerprints):
        return True, fingerprints[0]
    return False, None

def main():
    # 文件路径配置
    fingerprint_file = r"D:\paper\darknet\feature_attract\relay_fingerprints_result.txt"
    online_seq_file = r"D:\paper\darknet\feature_attract\time_feature\all_relays_time_sequences.txt"
    last_online_file = r"D:\paper\darknet\feature_attract\time_feature\relay_base_data.txt"
    output_file = r"D:\paper\darknet\feature_attract\partial_common_online_groups_final.txt"
    
    # 1. 按指纹分组
    print("===== 步骤1：按相同指纹分组 =====")
    fingerprint_groups, relay_fingerprints = read_fingerprint_groups(fingerprint_file)
    if not fingerprint_groups:
        print("未找到符合条件的指纹组，程序退出")
        return
    
    # 2. 读取在线序列和最后在线时间
    print("\n===== 步骤2：读取在线状态数据 =====")
    online_sequences = read_online_sequences(online_seq_file)
    last_online_data = read_last_online(last_online_file)
    print(f"成功读取 {len(online_sequences)} 条在线序列，{len(last_online_data)} 条最后在线时间")
    
    # 3. 对每个指纹组，查找至少2个中继同时在线的时间并验证指纹
    print("\n===== 步骤3：检查部分中继共同在线时间并验证指纹 =====")
    result_groups = []  # 最终符合条件的组
    
    for fp, relay_list in tqdm(fingerprint_groups.items(), desc="处理指纹组"):
        # 查找组中至少2个中继同时在线的时间点
        time_online_relays = find_partial_common_online_times(relay_list, online_sequences, last_online_data)
        if not time_online_relays:
            continue  # 无符合条件的共同在线时间
        
        # 验证每个时间点在线中继的指纹是否一致（确保每个时刻都有指纹）
        valid_time_details = []
        for dt, online_ips in time_online_relays.items():
            is_consistent, fp_value = verify_fingerprint_for_online_relays(online_ips, dt, relay_fingerprints)
            if is_consistent:
                valid_time_details.append({
                    "time": time_to_str(dt),
                    "online_relays": online_ips,
                    "fingerprint": fp_value
                })
        
        if valid_time_details:
            # 统计该组中所有符合条件的在线中继对
            all_online_pairs = set()
            for detail in valid_time_details:
                ips = detail["online_relays"]
                # 生成所有可能的中继对（去重）
                for i in range(len(ips)):
                    for j in range(i+1, len(ips)):
                        pair = tuple(sorted([ips[i], ips[j]]))  # 排序确保(a,b)和(b,a)视为同一对
                        all_online_pairs.add(pair)
            
            # 整理组信息
            result_groups.append({
                "fingerprint": fp,
                "total_relays": relay_list,  # 组内所有中继
                "valid_time_count": len(valid_time_details),  # 有效时间点数量
                "valid_time_details": valid_time_details,  # 每个有效时间点的详情
                "online_relay_pairs": list(all_online_pairs),  # 所有符合条件的中继对
                "pair_count": len(all_online_pairs)  # 中继对数量
            })
    
    # 4. 输出结果
    print(f"\n===== 步骤4：输出结果 =====")
    print(f"共找到 {len(result_groups)} 个符合条件的中继组（相同指纹+至少2个中继同时在线+该时间点指纹一致）")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("# 符合条件的中继组：相同指纹+至少2个中继同时在线+该时间点指纹一致\n")
        f.write("# 格式：组ID\t指纹\t组内总中继数\t有效时间点数量\t中继对数量\t示例时间点及在线中继\n\n")
        
        for i, group in enumerate(result_groups, 1):
            # 控制台输出
            print(f"\n===== 组 {i} =====")
            print(f"指纹：{group['fingerprint']}")
            print(f"组内总中继：{len(group['total_relays'])} 个")
            print(f"有效时间点数量：{group['valid_time_count']}")
            print(f"符合条件的中继对数量：{group['pair_count']}")
            print(f"示例时间点1：{group['valid_time_details'][0]['time']}，在线中继：{group['valid_time_details'][0]['online_relays']}")
            
            # 文件输出
            f.write(f"{i}\t")
            f.write(f"{group['fingerprint']}\t")
            f.write(f"{len(group['total_relays'])}\t")
            f.write(f"{group['valid_time_count']}\t")
            f.write(f"{group['pair_count']}\t")
            # 写入第一个有效时间点的详情作为示例
            first_detail = group['valid_time_details'][0]
            f.write(f"{first_detail['time']}:{','.join(first_detail['online_relays'])}...\n")
    
    print(f"\n结果已保存至：{output_file}")

if __name__ == "__main__":
    main()