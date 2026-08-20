import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib.pyplot as plt
import os
import json
import pandas as pd
from tqdm import tqdm
from collections import defaultdict, deque
from joblib import Parallel, delayed
import numba
from functools import partial
from matplotlib.patches import Patch  # 新增：用于图例绘制

# 配置多线程（使用所有可用CPU核心）
numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)


# -------------------------- 1. 并行解析时间序列（未修改） --------------------------
def parse_line(line):
    """单行列解析（并行单元）"""
    line = line.strip()
    if not line or line.startswith('#'):
        return None
    parts = line.split('\t')
    if len(parts) != 2:
        return None
    relay_id, seq_str = parts
    try:
        seq = eval(seq_str)
        if len(seq) == 2160:
            return relay_id
    except:
        return None


def parse_time_sequences(file_path, n_jobs=-1):
    """并行解析时间序列文件"""
    print("Reading time sequences (parallel parsing)...")
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()  # 单线程IO更高效
    
    # 并行解析所有行
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(parse_line)(line) for line in lines
    )
    
    relay_ids = [rid for rid in results if rid is not None]
    return np.array(relay_ids)


# -------------------------- 2. 并行构建距离矩阵（新增block统计） --------------------------
def process_distance_chunk(chunk, group_ids, group_id_to_idx):
    """并行处理单个距离数据块（返回有效索引和距离）"""
    csv_gid1 = chunk['group_id1'].astype(int).values
    csv_gid2 = chunk['group_id2'].astype(int).values
    dist = chunk['distance'].values
    
    # 过滤无效group_id
    valid_mask = np.isin(csv_gid1, group_ids) & np.isin(csv_gid2, group_ids)
    current_valid = np.sum(valid_mask)
    
    if not np.any(valid_mask):
        return None, current_valid  # 无有效数据
    
    # 映射索引并提取有效距离
    i = np.array([group_id_to_idx[gid] for gid in csv_gid1[valid_mask]])
    j = np.array([group_id_to_idx[gid] for gid in csv_gid2[valid_mask]])
    valid_dist = dist[valid_mask]
    
    return (i, j, valid_dist), current_valid


# -------------------------- 3. 核心函数与并行统计（新增group_block_dist） --------------------------
@numba.njit(parallel=True, fastmath=True)
def count_neighbors(valid_matrix, group_idx, threshold):
    """numba加速近邻计数"""
    group_dist = valid_matrix[group_idx]
    return np.sum(group_dist <= threshold) - 1  # 排除自身


def count_close_pairs_chunk(valid_matrix, indices, start, end, threshold):
    """并行统计近距离对（分块单元）"""
    chunk_dist = valid_matrix[indices[0][start:end], indices[1][start:end]]
    return np.sum(chunk_dist <= threshold)


def load_precomputed_data(group_info_path, distance_path, n_jobs=-1):
    """加载预计算数据（含block统计和距离矩阵并行构建）"""
    # 1. 加载组信息
    with open(group_info_path, 'r', encoding='utf-8') as f:
        group_info = json.load(f)
    
    # 2. 处理group_id映射
    group_ids = [int(gid) for gid in group_info.keys()]
    group_ids_sorted = sorted(group_ids)
    n_groups = len(group_ids_sorted)
    group_id_to_idx = {gid: idx for idx, gid in enumerate(group_ids_sorted)}
    
    # 3. 提取组元信息（新增block统计）
    groups = {}
    group_sizes = []
    unique_sequences = []
    group_block_dist = {}  # 关键新增：统计每个group的三类块数量
    for idx, gid in enumerate(group_ids_sorted):
        gid_str = str(gid)
        group_data = group_info[gid_str]
        
        # 基础组信息
        groups[gid] = {
            'size': group_data['size'],
            'representative': np.array(group_data['representative']),
            'members': group_data['members']  # 必须包含block_idx字段
        }
        group_sizes.append(group_data['size'])
        unique_sequences.append(np.array(group_data['representative']))
        
        # 统计当前group的三类块数量
        block_count = {0: 0, 1: 0, 2: 0}
        for member in group_data['members']:
            block_idx = member['block_idx']  # 从member中获取block分类
            block_count[block_idx] += 1
        group_block_dist[gid] = block_count
    
    # 4. 并行构建距离矩阵（核心优化点）
    print("Loading precomputed distance data...")
    distance_matrix = np.zeros((n_groups, n_groups), dtype=np.float64)
    chunk_size = 1_000_000  # 每块100万行
    total_valid = 0
    
    # 生成所有CSV分块（单线程读取，避免IO冲突）
    chunks = list(tqdm(
        pd.read_csv(distance_path, chunksize=chunk_size),
        desc="Loading CSV chunks",
        unit="chunk"
    ))
    
    # 并行处理分块（CPU密集型操作）
    print("Processing distance chunks in parallel...")
    partial_processor = partial(
        process_distance_chunk,
        group_ids=group_ids,
        group_id_to_idx=group_id_to_idx
    )
    
    # 并行处理所有分块，获取结果和有效数
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(partial_processor)(chunk) for chunk in chunks
    )
    
    # 合并结果到距离矩阵（单线程，避免锁竞争）
    pbar = tqdm(total=len(chunks), desc="Building distance matrix", unit="chunk")
    for result, current_valid in results:
        total_valid += current_valid
        if result is not None:
            i, j, valid_dist = result
            distance_matrix[i, j] = valid_dist
            distance_matrix[j, i] = valid_dist  # 对称矩阵
        pbar.update(1)
    pbar.close()
    
    np.fill_diagonal(distance_matrix, 0.0)  # 对角线自身距离为0
    print(f"Total valid distance pairs loaded: {total_valid:,}\n")
    
    # 5. 并行统计近距离组对
    print("===== Distance Statistics =====")
    valid_matrix = distance_matrix[:n_groups, :n_groups]
    upper_tri_mask = np.triu(np.ones_like(valid_matrix, dtype=bool), k=1)  # 用于直方图
    indices = np.where(upper_tri_mask)
    total_pairs = len(indices[0])
    print(f"Total valid group pairs: {total_pairs:,}")
    
    threshold = 0.01
    chunk_size_stats = 1_000_000
    n_chunks = (total_pairs + chunk_size_stats - 1) // chunk_size_stats
    chunk_ranges = [(i * chunk_size_stats, min((i + 1) * chunk_size_stats, total_pairs)) 
                   for i in range(n_chunks)]
    
    partial_counter = partial(
        count_close_pairs_chunk, 
        valid_matrix, 
        indices, 
        threshold=threshold
    )
    
    print("Counting pairs (distance ≤ 0.01) in parallel...")
    chunk_counts = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(partial_counter)(start, end) for start, end in chunk_ranges
    )
    close_count = sum(chunk_counts)
    
    close_ratio = (close_count / total_pairs) * 100 if total_pairs > 0 else 0.0
    print(f"Pairs with distance ≤ 0.01: {close_count:,} ({close_ratio:.6f}%)\n")
    
    # 6. 多线程统计近邻数
    print("===== Neighbor Count Statistics =====")
    neighbor_counts = np.zeros(n_groups, dtype=int)
    
    for group_idx in tqdm(range(n_groups),
                         desc="Calculating neighbor counts",
                         unit="group"):
        neighbor_counts[group_idx] = count_neighbors(valid_matrix, group_idx, threshold)
    
    # 输出近邻统计
    print(f"Neighbor count stats (distance ≤ 0.01):")
    print(f"- Mean: {np.mean(neighbor_counts):.1f}")
    print(f"- Median: {np.median(neighbor_counts):.1f}")
    print(f"- Min/Max: {np.min(neighbor_counts)}/{np.max(neighbor_counts)}")
    core_candidate_ratio = (np.sum(neighbor_counts >= 5) / n_groups) * 100
    print(f"- Core candidates (≥5 neighbors): {np.sum(neighbor_counts >=5):,} ({core_candidate_ratio:.2f}%)\n")
    
    return {
        'groups': groups,
        'group_sizes': np.array(group_sizes),
        'unique_sequences': np.array(unique_sequences),
        'distance_matrix': distance_matrix,
        'n_groups': n_groups,
        'group_ids': group_ids_sorted,
        'group_id_to_idx': group_id_to_idx,
        'neighbor_counts': neighbor_counts,
        'close_ratio': close_ratio,
        'group_block_dist': group_block_dist,  # 新增：block统计
        'upper_tri_mask': upper_tri_mask       # 新增：上三角掩码（直方图用）
    }


# -------------------------- 4. 单链接聚类（保留逻辑，新增block统计） --------------------------
def single_linkage_clustering(distance_matrix):  # 移除eps和min_samples参数
    n_samples = distance_matrix.shape[0]
    if n_samples == 0:
        return np.array([]), []
    
    clusters = [[i] for i in range(n_samples)]
    cluster_dist = distance_matrix.copy()
    np.fill_diagonal(cluster_dist, np.inf)
    
    print(f"\nSingle Linkage Clustering: Initial clusters = {len(clusters)}")
    pbar = tqdm(total=n_samples - 1, desc="Merging clusters", unit="merge")
    
    while len(clusters) > 1:
        # 找到当前距离最近的两个簇（无需检查距离是否≤eps）
        min_dist_idx = np.unravel_index(np.argmin(cluster_dist), cluster_dist.shape)
        i, j = min_dist_idx
        
        # 确保i < j以避免索引问题
        if i > j:
            i, j = j, i
        
        # 合并簇i和簇j
        clusters[i].extend(clusters[j])
        
        # 更新簇间距离矩阵（单链接规则）
        mask = np.ones(cluster_dist.shape[0], dtype=bool)
        mask[j] = False
        new_dist = np.minimum(cluster_dist[i, mask], cluster_dist[j, mask])
        
        cluster_dist = np.delete(cluster_dist, j, axis=0)
        cluster_dist = np.delete(cluster_dist, j, axis=1)
        cluster_dist[i, :] = new_dist
        cluster_dist[:, i] = new_dist
        cluster_dist[i, i] = np.inf
        
        # 删除被合并的簇j
        del clusters[j]
        
        pbar.update(1)
    pbar.close()
    
    # 移除min_samples过滤，所有簇均为有效（仅保留一个大簇）
    labels = np.full(n_samples, 0)  # 所有样本属于同一个簇（ID=0）
    valid_clusters = [clusters[0]]  # 仅一个簇
    
    print(f"Final clusters: {len(valid_clusters)}")
    return labels, valid_clusters


def cluster_unique_sequences(data, n_jobs=-1):  # 移除eps和min_samples参数
    n_unique = data['n_groups']
    distance_matrix = data['distance_matrix'][:n_unique, :n_unique]
    
    print("===== Starting Single Linkage Clustering =====")
    print(f"Total unique groups: {n_unique:,}")
    
    # 执行无约束的单链接聚类
    labels, valid_clusters = single_linkage_clustering(distance_matrix)
    
    # 统计簇信息（移除min_samples过滤）
    cluster_stats = defaultdict(lambda: {'group_count': 0, 'sample_count': 0, 'block_dist': {0:0,1:0,2:0}})
    for cluster_id, cluster in enumerate(valid_clusters):
        group_count = len(cluster)
        sample_count = sum(data['group_sizes'][idx] for idx in cluster)
        
        # 统计当前簇的三类块数量
        block_dist = {0:0, 1:0, 2:0}
        for idx in cluster:
            gid = data['group_ids'][idx]
            current_group_block = data['group_block_dist'][gid]
            for b_idx in [0,1,2]:
                block_dist[b_idx] += current_group_block[b_idx]
        
        cluster_stats[cluster_id] = {
            'group_count': group_count,
            'sample_count': sample_count,
            'block_dist': block_dist
        }
    
    # 标记核心簇（所有样本均为核心）
    is_core = np.ones(n_unique, dtype=bool)
    
    # 统计结果（移除min_samples相关输出）
    n_clusters = len(valid_clusters)
    total_clustered_samples = sum(stat['sample_count'] for stat in cluster_stats.values())
    
    print(f"\n===== Clustering Results Summary =====")
    print(f"- Total clusters: {n_clusters}")
    print(f"- Clustered original samples: {total_clustered_samples:,}")
    
    return {
        'labels': labels,
        'cluster_stats': cluster_stats,
        'is_core': is_core,
        'reachability': None,
        'order': None
    }


# -------------------------- 5. 可视化模块（核心：三类块彩色热力图） --------------------------
def plot_distance_distribution(distance_matrix, save_path, output_dir):
    """
    绘制序列距离分布直方图（参考目标代码风格）
    """
    n_groups = distance_matrix.shape[0]
    print("\nGenerating sequence distance distribution histogram...")
    
    # 1. 提取上三角元素（排除对角线，避免重复）
    upper_triangle_mask = np.triu(np.ones((n_groups, n_groups), dtype=bool), k=1)
    distance_values = distance_matrix[upper_triangle_mask]
    
    # 2. 过滤无效值（排除极小值，避免计算误差）
    valid_distance_values = distance_values[distance_values > 1e-6]
    
    # 3. 处理无有效距离的极端情况
    if len(valid_distance_values) == 0:
        print("Warning: No valid distance values found! Check CSV and group_info matching.")
        return None
    
    # 4. 计算距离统计量
    distance_stats = {
        "Min": np.min(valid_distance_values),
        "Max": np.max(valid_distance_values),
        "Mean": np.mean(valid_distance_values),
        "Median": np.median(valid_distance_values),
        "25% Percentile": np.percentile(valid_distance_values, 25),
        "75% Percentile": np.percentile(valid_distance_values, 75),
        "90% Percentile": np.percentile(valid_distance_values, 90)
    }
    
    # 5. 打印统计信息
    print("\n===== Sequence Distance Distribution Statistics =====")
    for key, val in distance_stats.items():
        print(f"{key}: {val:.6f}")
    
    # 6. 绘制直方图
    plt.figure(figsize=(10, 4))
    plt.hist(
        valid_distance_values,
        bins=50,
        alpha=0.7,
        color='skyblue',
        edgecolor='black'
    )
    
    # 添加中位数和75%分位数参考线
    plt.axvline(
        distance_stats["Median"],
        color='red',
        linestyle='--',
        label=f'Median: {distance_stats["Median"]:.4f}'
    )
    plt.axvline(
        distance_stats["75% Percentile"],
        color='orange',
        linestyle='--',
        label=f'75% Percentile: {distance_stats["75% Percentile"]:.4f}'
    )
    
    # 设置标签和标题
    plt.xlabel('Sequence Distance (1 - Correlation Coefficient)')
    plt.ylabel('Frequency')
    plt.title('Sequence Distance Distribution Histogram')
    plt.legend()
    
    # 保存图像
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Distance distribution histogram saved to: {save_path}")
    
    return distance_stats


def prepare_visualization_data(data, clustering_result):
    labels = clustering_result['labels']
    groups = data['groups']
    group_ids = data['group_ids']
    
    # 筛选所有簇（移除单样本簇的排除逻辑）
    valid_cluster_ids = list(clustering_result['cluster_stats'].keys())
    
    # 筛选所有非噪声组（移除噪声标记）
    non_noise_mask = labels != -1  # 此时所有样本均为非噪声（labels全为0）
    valid_cluster_mask = np.isin(labels, valid_cluster_ids)
    final_valid_mask = non_noise_mask & valid_cluster_mask
    valid_group_indices = np.where(final_valid_mask)[0]
    
    # 按簇标签排序（保留所有簇）
    valid_labels = labels[final_valid_mask]
    sorted_idx = np.argsort(valid_labels)
    sorted_group_indices = valid_group_indices[sorted_idx]
    
    
    # 收集序列和对应的block索引（保留所有样本）
    all_sequences = []
    all_block_idx = []
    for group_idx in sorted_group_indices:
        gid = group_ids[group_idx]
        group_members = groups[gid]['members']
        unique_seq = groups[gid]['representative']
        
        for member in group_members:
            b_idx = member['block_idx']
            all_sequences.append(unique_seq)
            all_block_idx.append(b_idx)
    
    print(f"Visualization data: {len(all_sequences):,} samples from {len(valid_cluster_ids):,} clusters")
    return np.array(all_sequences), np.array(all_block_idx)

def plot_binary_heatmap(sequences, block_idx, title, save_path):
    """
    三类块彩色热力图（核心修改：按block分类着色）
    """
    if len(sequences) == 0:
        print("Warning: No sequences to plot")
        return
    
    # 1. 三类块颜色配置（完全参考目标代码）
    color_map = {
        0: {'online': '#f10100', 'offline': '#feffef'},  # Block0：红色（在线）、浅黄（离线）
        1: {'online': '#015697', 'offline': '#feffef'},  # Block1：深蓝色（在线）、浅黄（离线）
        2: {'online': '#01847c', 'offline': '#feffef'}   # Block2：深绿色（在线）、浅黄（离线）
    }
    
    # 2. 初始化RGB图像（时间点×序列数×3通道）
    seq_len = sequences.shape[1]  # 时间点数量（如2160）
    n_seq = sequences.shape[0]    # 序列总数
    img = np.zeros((seq_len, n_seq, 3), dtype=np.uint8)  # 8位RGB格式
    
    # 3. 逐序列、逐时间点填充颜色
    for seq_idx in tqdm(range(n_seq), desc="Generating colored heatmap", unit="seq"):
        current_block = block_idx[seq_idx]  # 当前序列的block分类
        current_seq = sequences[seq_idx]    # 当前序列的在线状态
        
        for time_idx in range(seq_len):
            status = current_seq[time_idx]  # 0=离线，1=在线
            # 根据block和状态获取颜色HEX
            color_hex = color_map[current_block]['online'] if status == 1 else color_map[current_block]['offline']
            # 转换HEX到RGB（如#f10100 → [241, 1, 0]）
            img[time_idx, seq_idx] = np.array([int(color_hex[i:i+2], 16) for i in (1, 3, 5)])
    
    # 4. 绘制图像
    plt.figure(figsize=(18, 6))  # 宽高比适配多序列（横向长图）
    plt.imshow(img, aspect='auto', interpolation='none')  # 自动调整像素比例
    
    # 5. 设置标题和标签
    plt.title(title, fontsize=15, pad=20)
    plt.xlabel('Sorted Sequences (Same Patterns Clustered, Excluded Single-Sample Clusters)', fontsize=12, labelpad=10)
    plt.ylabel('Time Points (240 = 10 Days)', fontsize=12, labelpad=10)
    
    # 6. 添加图例（区分三类块的在线/离线状态）
    legend_elements = [
        Patch(facecolor=color_map[0]['online'], label='Block0 (Online)'),
        Patch(facecolor=color_map[0]['offline'], label='Block0 (Offline)'),
        Patch(facecolor=color_map[1]['online'], label='Block1 (Online)'),
        Patch(facecolor=color_map[1]['offline'], label='Block1 (Offline)'),
        Patch(facecolor=color_map[2]['online'], label='Block2 (Online)'),
        Patch(facecolor=color_map[2]['offline'], label='Block2 (Offline)')
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.25, 1), fontsize=10)
    
    # 7. 保存图像（高分辨率300DPI）
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Heatmap saved to: {save_path}")


def print_smallest_10_clusters(cluster_stats):
    """
    打印最小的10个簇（参考目标代码格式）
    """
    if len(cluster_stats) == 0:
        print("No valid clusters to print")
        return
    
    # 按样本数升序排序
    sorted_clusters = sorted(
        cluster_stats.items(),
        key=lambda x: x[1]['sample_count'],
        reverse=False
    )
    top10_smallest = sorted_clusters[:10]
    n_print = len(top10_smallest)
    
    print(f"\n===== Top {n_print} Smallest Clusters (by Sample Count) =====")
    print(f"{'Rank':<4} {'Cluster ID':<10} {'Sample Count':<12} {'Group Count':<12} {'Block0 Count':<12} {'Block1 Count':<12} {'Block2 Count':<12}")
    print("-" * 80)
    for rank, (cluster_id, stats) in enumerate(top10_smallest, 1):
        # 标记单样本簇（可视化中被排除）
        sample_note = "(Single-sample, excluded in plot)" if stats['sample_count'] == 1 else ""
        print(f"{rank:<4} {cluster_id:<10} {stats['sample_count']:<12} {stats['group_count']:<12} "
              f"{stats['block_dist'][0]:<12} {stats['block_dist'][1]:<12} {stats['block_dist'][2]:<12} {sample_note}")
    print()


# -------------------------- 6. 主函数（整合所有模块） --------------------------
def main():
    # 路径配置（根据实际情况调整）
    input_file = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences.txt")
    group_info_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/240block_group_info.json")
    distance_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/240block_group_distances.csv")
    output_dir = os.path.join(BASE_DIR, "feature_attract/time_feature/heatmaps_single_linkage")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 并行解析时间序列
    relay_ids = parse_time_sequences(input_file, n_jobs=-1)
    print(f"Successfully parsed {len(relay_ids):,} relays' time sequences\n")
    
    # 2. 加载预计算数据（含block统计）
    precomputed_data = load_precomputed_data(group_info_path, distance_path, n_jobs=-1)
    n_unique = precomputed_data['n_groups']
    group_sizes = precomputed_data['group_sizes']
    print(f"Loaded {n_unique:,} unique sequence groups\n")
    
    # 3. 生成距离分布直方图
    hist_save_path = os.path.join(output_dir, "sequence_distance_distribution.png")
    distance_stats = plot_distance_distribution(
        distance_matrix=precomputed_data['distance_matrix'],
        save_path=hist_save_path,
        output_dir=output_dir
    )
    
    # 4. 打印TOP10样本量最大的组
    print("===== Top 10 Unique Groups by Sample Count =====")
    top10_idx = np.argsort(group_sizes)[::-1][:10]
    print(f"{'Rank':<4} {'Group ID':<8} {'Sample Count':<12}")
    print("-" * 30)
    for rank, idx in enumerate(top10_idx, 1):
        gid = precomputed_data['group_ids'][idx]
        size = group_sizes[idx]
        print(f"{rank:<4} {gid:<8} {size:<12}")
    print()
    
    # 5. 聚类参数（可参考距离统计量调整，如75%分位数）
    eps = 0.75        # 簇间最大距离（建议根据distance_stats调整）
    min_samples = 5 # 最小簇大小（过滤小簇）
    n_jobs = -1       # 并行核心数（-1表示使用所有核心）
    
    # 6. 执行单链接聚类
    clustering_result = cluster_unique_sequences(
        precomputed_data,
        n_jobs=n_jobs
    )
    
    # 7. 打印最小的10个簇
    print_smallest_10_clusters(clustering_result['cluster_stats'])
    
    # 8. 生成彩色热力图
    print("\n===== Preparing Visualization =====")
    visualization_seq, visualization_block = prepare_visualization_data(precomputed_data, clustering_result)
    if len(visualization_seq) > 0:
        # 计算有效簇数量（排除单样本）
        valid_cluster_count = len([c for c in clustering_result['cluster_stats'].values() if c['sample_count']>1])
        heatmap_title = (
            f"Single Linkage Clustering Result (eps={eps}, min_samples={min_samples})\n"
            f"Clustered Samples: {len(visualization_seq):,}, Valid Clusters (≥5 samples): {valid_cluster_count}"
        )
        heatmap_path = os.path.join(output_dir, "single_linkage_clustering_color_heatmap.png")
        plot_binary_heatmap(visualization_seq, visualization_block, heatmap_title, heatmap_path)
    else:
        print("No valid visualization data (all clusters are single-sample)")
    
    print("\n===== All Tasks Completed Successfully =====")


if __name__ == "__main__":
    main()