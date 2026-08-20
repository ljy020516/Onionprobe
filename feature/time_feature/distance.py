import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import os
import json
from tqdm import tqdm
from collections import defaultdict
import numba  # 需安装：pip install numba
import argparse

# 设置中文字体（若不需要中文，可删除）
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- 关键修复：移除global，用参数传递batch_start --------------------------
@numba.njit(parallel=True, fastmath=True)
def batch_corr_distance(batch_seqs, all_seqs, batch_start):
    """
    批量计算距离（numba多线程加速）
    batch_start: 当前批的全局起始索引（用于判断上三角，避免重复计算）
    适配任意长度序列（此处实际处理240长度子块）
    """
    batch_size = batch_seqs.shape[0]
    n_unique = all_seqs.shape[0]
    seq_len = batch_seqs.shape[1]  # 自动适配240长度，无需硬编码
    distances = np.zeros((batch_size, n_unique), dtype=np.float64)
    
    # 多线程循环计算
    for i in numba.prange(batch_size):
        u = batch_seqs[i]
        u_mean = np.mean(u)
        u_std = np.std(u)
        
        for j in range(n_unique):
            # 仅计算上三角（当前序列的全局ID < j，避免重复）
            global_id_i = batch_start + i
            if global_id_i >= j:
                continue
            
            v = all_seqs[j]
            v_mean = np.mean(v)
            v_std = np.std(v)
            
            # 计算协方差（向量化加速，适配任意长度）
            cov = np.mean((u - u_mean) * (v - v_mean))
            
            # 避免除以0，距离非负
            if u_std * v_std < 1e-10:
                distances[i, j] = 1.0
            else:
                corr = cov / (u_std * v_std)
                distances[i, j] = max(0.0, 1.0 - corr)
    
    return distances

def parse_time_sequences(file_path):
    """解析时间序列（适配720长度序列，原2160逻辑已修改）"""
    relay_ids = []
    sequences = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="读取720长度时间序列"):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            parts = line.split('\t')
            if len(parts) != 2:
                continue
            
            relay_id, seq_str = parts
            try:
                # 解析序列（去掉方括号，转整数列表）
                seq = np.array([int(x.strip()) for x in seq_str.strip('[]').split(',')], dtype=int)
                # 关键修改：校验序列长度为720（截取后的目标长度）
                if len(seq) == 720:
                    relay_ids.append(relay_id)
                    sequences.append(seq)
                else:
                    print(f"跳过异常行（relay_id={relay_id}）：序列长度={len(seq)}，需为720")
            except (ValueError, IndexError) as e:
                print(f"跳过异常行（relay_id={relay_id}）：{e}")
                continue

    return np.array(relay_ids), np.array(sequences, dtype=int)

def split_720_into_3blocks(sequences):
    """关键修改：将720长度序列等分为3个240长度子块"""
    block1 = sequences[:, 0:240]    # 第1块：0-239（240个元素）
    block2 = sequences[:, 240:480]  # 第2块：240-479（240个元素）
    block3 = sequences[:, 480:720]  # 第3块：480-719（240个元素）
    # 校验每个子块长度（避免索引错误）
    assert block1.shape[1] == 240 and block2.shape[1] == 240 and block3.shape[1] == 240, \
        "720序列拆分后子块长度不为240！"
    return block1, block2, block3

def separate_constant_blocks(blocks, relay_ids):
    """过滤全0/全1块（适配240长度子块，原720逻辑已修改）"""
    valid_blocks = []
    block_length = 240  # 关键修改：子块长度从720改为240
    total_blocks = 0    
    zero_blocks = 0     
    one_blocks = 0      
    
    for block_idx, block in enumerate(blocks):
        total_blocks += len(block)
        for i in range(len(block)):
            seq = block[i]
            seq_sum = seq.sum()
            # 关键修改：基于240长度判断全0/全1
            if seq_sum == 0:
                zero_blocks += 1
            elif seq_sum == block_length:  # 全1：和为240
                one_blocks += 1
            else:
                valid_blocks.append({
                    'relay_id': relay_ids[i],
                    'block_idx': block_idx,  # 0=第1个240块，1=第2个，2=第3个
                    'sequence': seq
                })
    
    stats = {
        'total_blocks': total_blocks,       # 总子块数 = 中继数 × 3（每个中继3个240块）
        'zero_blocks': zero_blocks,         # 全0的240块数量
        'one_blocks': one_blocks,           # 全1的240块数量
        'valid_blocks': len(valid_blocks)   # 非全0/全1的有效240块数量
    }
    return valid_blocks, stats

def group_identical_blocks(valid_blocks):
    """相同序列分组（适配240长度子块，逻辑不变，仅序列长度变化）"""
    group_info = {}
    seq_to_group = {}
    group_id = 0
    
    for block in tqdm(valid_blocks, desc="分组相同240长度子块"):
        seq = block['sequence']
        seq_key = seq.tobytes()  # 用字节哈希快速判断序列是否相同（高效）
        
        if seq_key in seq_to_group:
            gid = seq_to_group[seq_key]
            group_info[gid]['members'].append({
                'relay_id': block['relay_id'],
                'block_idx': block['block_idx']  # 记录该子块属于原720序列的第几个240块
            })
        else:
            group_info[group_id] = {
                'representative': seq,  # 该组的序列代表（240长度）
                'members': [{
                    'relay_id': block['relay_id'],
                    'block_idx': block['block_idx']
                }],
                'size': 1  # 初始组大小为1
            }
            seq_to_group[seq_key] = group_id
            group_id += 1
    
    # 更新每组的实际大小（成员数量）
    for gid in group_info:
        group_info[gid]['size'] = len(group_info[gid]['members'])
    
    # 提取独特序列（按组ID排序，确保顺序一致）
    unique_sequences = np.array([group_info[gid]['representative'] for gid in sorted(group_info.keys())])
    
    return group_info, unique_sequences, seq_to_group

def compute_group_distances(unique_sequences, output_csv_path, batch_size=200, csv_batch_write=1_000_000):
    """分块计算距离（适配240长度序列，逻辑不变，仅输入序列长度变化）"""
    n_unique = len(unique_sequences)
    if n_unique < 2:
        print("独特240子块数<2，无需计算距离")
        with open(output_csv_path, 'w', encoding='utf-8') as f:
            f.write("group_id1,group_id2,distance\n")
        return 0
    
    # 计算总待计算的序列对（上三角矩阵，无重复）
    total_pairs = n_unique * (n_unique - 1) // 2
    print(f"开始计算 {n_unique:,} 个240长度子块的距离（共 {total_pairs:,} 组对）")
    print(f"CPU核心数：{numba.config.NUMBA_NUM_THREADS}，每批处理 {batch_size} 个序列")
    
    # 初始化CSV表头
    with open(output_csv_path, 'w', encoding='utf-8') as f:
        f.write("group_id1,group_id2,distance\n")
    
    # 分块计算变量（无global，参数传递）
    batch_start = 0
    written_count = 0
    temp_records = []
    
    # 实时进度条（按批更新）
    total_batches = (n_unique + batch_size - 1) // batch_size
    pbar = tqdm(total=total_batches, desc="距离计算进度")
    
    while batch_start < n_unique:
        batch_end = min(batch_start + batch_size, n_unique)
        current_batch = unique_sequences[batch_start:batch_end]
        
        # 调用多线程距离计算（适配240长度序列）
        dist_matrix = batch_corr_distance(current_batch, unique_sequences, batch_start)
        
        # 提取有效记录（仅保留 j > i 且 距离>0 的对，避免重复和无效值）
        for i in range(len(current_batch)):
            global_id1 = batch_start + i
            # 筛选符合条件的j索引（j > global_id1 且 距离>0）
            valid_j = np.where((np.arange(n_unique) > global_id1) & (dist_matrix[i] > 0))[0]
            if len(valid_j) == 0:
                continue
            # 收集记录（保留6位小数，平衡精度和文件大小）
            for j in valid_j:
                temp_records.append(f"{global_id1},{j},{dist_matrix[i, j]:.6f}")
        
        # 批量写入CSV（每积累100万条写一次，减少IO开销）
        if len(temp_records) >= csv_batch_write:
            with open(output_csv_path, 'a', encoding='utf-8') as f:
                f.write('\n'.join(temp_records) + '\n')
            written_count += len(temp_records)
            temp_records = []
            pbar.set_postfix({"已写入": f"{written_count:,}/{total_pairs:,}"})
        
        # 更新批起始位置和进度条
        batch_start = batch_end
        pbar.update(1)
    
    # 写入剩余记录（避免最后一批未写入）
    if temp_records:
        with open(output_csv_path, 'a', encoding='utf-8') as f:
            f.write('\n'.join(temp_records) + '\n')
        written_count += len(temp_records)
    
    pbar.close()
    print(f"\n距离计算完成！实际生成 {written_count:,} 条记录（预期 {total_pairs:,} 条）")
    
    # 校验记录数（允许微小误差，如浮点精度导致的距离=0）
    if abs(written_count - total_pairs) > 10:
        print(f"警告：记录数不匹配（可能漏算），请检查序列是否存在异常")
    else:
        print("记录数校验通过")
    
    return written_count

def main(input_file, group_info_path, distance_path):
    # -------------------------- 关键修改：输入文件需为720长度序列文件 --------------------------
    # input_file = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_last720_2025.txt")  # 替换为你的720长度序列文件路径
    # output_dir = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances")  # 输出目录（新增240blocks后缀区分）
    # os.makedirs(output_dir, exist_ok=True)  # 自动创建目录（若不存在）
    
    # 1. 解析720长度原始数据
    relay_ids, sequences = parse_time_sequences(input_file)
    total_relays = len(relay_ids)
    if total_relays == 0:
        print("未解析到有效720长度序列，程序退出")
        return
    print(f"成功解析 {total_relays:,} 个中继的720长度时间序列\n")
    
    # 2. 关键步骤：将720长度序列拆分为3个240长度子块
    block1_240, block2_240, block3_240 = split_720_into_3blocks(sequences)
    blocks = (block1_240, block2_240, block3_240)  # 3个240长度子块的集合
    print(f"已将720长度序列拆分为3个240长度子块，每个子块维度：{block1_240.shape}\n")
    
    # 3. 过滤全0/全1的240子块
    valid_blocks, block_stats = separate_constant_blocks(blocks, relay_ids)
    print("===== 240长度子块统计信息 =====")
    print(f"总子块数：{block_stats['total_blocks']:,}（{total_relays:,} 个中继 × 3 个子块）")
    print(f"全0子块数：{block_stats['zero_blocks']:,}（占比：{block_stats['zero_blocks']/block_stats['total_blocks']:.2%}）")
    print(f"全1子块数：{block_stats['one_blocks']:,}（占比：{block_stats['one_blocks']/block_stats['total_blocks']:.2%}）")
    print(f"有效子块数：{block_stats['valid_blocks']:,}（占比：{block_stats['valid_blocks']/block_stats['total_blocks']:.2%}）\n")
    
    if not valid_blocks:
        print("无有效240子块可处理（全为0或1），程序退出")
        return
    
    # 4. 相同240子块分组（去重）
    group_info, unique_sequences, seq_to_group = group_identical_blocks(valid_blocks)
    n_unique = len(group_info)
    print(f"分组完成：{block_stats['valid_blocks']:,} 个有效子块 → 合并为 {n_unique:,} 个独特序列组\n")
    
    # 5. 多线程计算独特子块间的距离（上三角矩阵，无重复）
    # distance_path = os.path.join(output_dir, "240block_group_distances_2025.csv")
    compute_group_distances(
        unique_sequences,
        distance_path,
        batch_size=200,        # 每批处理200个序列（内存友好，可根据CPU调整）
        csv_batch_write=1_000_000  # 每100万条写一次CSV（减少IO耗时）
    )
    
    # 6. 保存分组信息（JSON格式，便于后续分析）
    # group_info_path = os.path.join(output_dir, "240block_group_info_2025.json")
    # 转换为JSON可序列化格式（numpy数组→列表，组ID→字符串）
    serializable_group_info = {}
    for gid in sorted(group_info.keys()):
        group = group_info[gid]
        serializable_group_info[str(gid)] = {
            'representative': group['representative'].tolist(),  # 240长度序列→列表
            'members': group['members'],  # 包含该序列的中继ID和子块索引
            'size': group['size']         # 该组包含的子块数量
        }
    with open(group_info_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_group_info, f, ensure_ascii=False, indent=2)
    print(f"\n240子块分组信息已保存至：{group_info_path}")
    print(f"距离计算结果已保存至：{distance_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='计算时间序列分组距离')
    parser.add_argument('--input_file', type=str, required=True, 
                        help='输入的720长度时间序列文件路径')
    parser.add_argument('--group_info_file', type=str, required=True,
                        help='输出的分组信息JSON文件路径')
    parser.add_argument('--distance_file', type=str, required=True,
                        help='输出的距离CSV文件路径')
    
    args = parser.parse_args()
    
    # 配置numba多线程（使用所有可用CPU核心，加速距离计算）
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    main(args.input_file, args.group_info_file, args.distance_file)