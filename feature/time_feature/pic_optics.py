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

# 配置多线程（使用所有可用CPU核心）
numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)


# -------------------------- 1. 并行解析时间序列（未修改） --------------------------
def parse_line(line):
    line = line.strip()
    if not line or line.startswith('#'):
        return None
    parts = line.split('\t')
    if len(parts) != 2:
        return None
    relay_id, seq_str = parts
    try:
        seq = eval(seq_str)
        if len(seq) == 720:
            return relay_id
    except:
        return None


def parse_time_sequences(file_path, n_jobs=-1):
    print("Reading time sequences (parallel parsing)...")
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
    
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(parse_line)(line) for line in lines
    )
    
    relay_ids = [rid for rid in results if rid is not None]
    return np.array(relay_ids)


# -------------------------- 2. 并行构建距离矩阵（未修改） --------------------------
def process_distance_chunk(chunk, group_ids, group_id_to_idx):
    csv_gid1 = chunk['group_id1'].astype(int).values
    csv_gid2 = chunk['group_id2'].astype(int).values
    dist = chunk['distance'].values
    
    valid_mask = np.isin(csv_gid1, group_ids) & np.isin(csv_gid2, group_ids)
    current_valid = np.sum(valid_mask)
    
    if not np.any(valid_mask):
        return None, current_valid
    
    i = np.array([group_id_to_idx[gid] for gid in csv_gid1[valid_mask]])
    j = np.array([group_id_to_idx[gid] for gid in csv_gid2[valid_mask]])
    valid_dist = dist[valid_mask]
    
    return (i, j, valid_dist), current_valid


# -------------------------- 3. 核心函数与并行统计（未修改） --------------------------
@numba.njit(parallel=True, fastmath=True)
def count_neighbors(valid_matrix, group_idx, threshold):
    group_dist = valid_matrix[group_idx]
    return np.sum(group_dist <= threshold) - 1


def count_close_pairs_chunk(valid_matrix, indices, start, end, threshold):
    chunk_dist = valid_matrix[indices[0][start:end], indices[1][start:end]]
    return np.sum(chunk_dist <= threshold)


def load_precomputed_data(group_info_path, distance_path, n_jobs=-1):
    with open(group_info_path, 'r', encoding='utf-8') as f:
        group_info = json.load(f)
    
    group_ids = [int(gid) for gid in group_info.keys()]
    group_ids_sorted = sorted(group_ids)
    n_groups = len(group_ids_sorted)
    group_id_to_idx = {gid: idx for idx, gid in enumerate(group_ids_sorted)}
    
    groups = {}
    group_sizes = []
    unique_sequences = []
    group_block_dist = {}  # key: group_id, value: {0: count, 1: count, 2: count}
    for idx, gid in enumerate(group_ids_sorted):
        gid_str = str(gid)
        group_data = group_info[gid_str]
        groups[gid] = {
            'size': group_data['size'],
            'representative': np.array(group_data['representative']),
            'members': group_data['members']
        }
        group_sizes.append(group_data['size'])
        unique_sequences.append(np.array(group_data['representative']))
        
        # 统计当前组的三种块数量
        block_count = {0: 0, 1: 0, 2: 0}
        for member in group_data['members']:
            block_idx = member['block_idx']
            block_count[block_idx] += 1
        group_block_dist[gid] = block_count
    
    print("Loading precomputed distance data...")
    distance_matrix = np.zeros((n_groups, n_groups), dtype=np.float64)
    chunk_size = 1_000_000
    total_valid = 0
    
    chunks = list(tqdm(
        pd.read_csv(distance_path, chunksize=chunk_size),
        desc="Loading CSV chunks",
        unit="chunk"
    ))
    
    print("Processing distance chunks in parallel...")
    partial_processor = partial(
        process_distance_chunk,
        group_ids=group_ids,
        group_id_to_idx=group_id_to_idx
    )
    
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(partial_processor)(chunk) for chunk in chunks
    )
    
    pbar = tqdm(total=len(chunks), desc="Building distance matrix", unit="chunk")
    for result, current_valid in results:
        total_valid += current_valid
        if result is not None:
            i, j, valid_dist = result
            distance_matrix[i, j] = valid_dist
            distance_matrix[j, i] = valid_dist
        pbar.update(1)
    pbar.close()
    
    np.fill_diagonal(distance_matrix, 0.0)
    print(f"Total valid distance pairs loaded: {total_valid:,}\n")
    
    print("===== Distance Statistics =====")
    valid_matrix = distance_matrix[:n_groups, :n_groups]
    upper_tri_mask = np.triu(np.ones_like(valid_matrix, dtype=bool), k=1)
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
    
    print("===== Neighbor Count Statistics =====")
    neighbor_counts = np.zeros(n_groups, dtype=int)
    
    for group_idx in tqdm(range(n_groups),
                         desc="Calculating neighbor counts",
                         unit="group"):
        neighbor_counts[group_idx] = count_neighbors(valid_matrix, group_idx, threshold)
    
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
        'group_block_dist': group_block_dist,
        'upper_tri_mask': upper_tri_mask  # 新增：返回上三角掩码用于直方图
    }


# -------------------------- 4. OPTICS聚类（未修改） --------------------------
@numba.njit(fastmath=True)
def compute_core_distance(distances, min_samples):
    if len(distances) < min_samples:
        return np.inf
    sorted_dists = np.sort(distances)
    return sorted_dists[min_samples - 1]


def parallel_core_distance(distance_matrix, min_samples, n_jobs=-1):
    n_samples = distance_matrix.shape[0]
    print(f"\nStep 1/3: Calculating core distances (total {n_samples} samples)")
    
    core_distances = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(compute_core_distance)(distance_matrix[i], min_samples)
        for i in range(n_samples)
    )
    return np.array(core_distances)


def optics_ordered_queue(distance_matrix, core_distances, min_samples, eps):
    n_samples = distance_matrix.shape[0]
    reachability = np.full(n_samples, np.inf)
    processed = np.full(n_samples, False)
    order = []
    
    print(f"\nStep 2/3: Processing ordered queue (total {n_samples} samples)")
    pbar = tqdm(total=n_samples, desc="Processing samples", unit="sample")
    
    for i in range(n_samples):
        if processed[i]:
            continue
        
        queue = deque()
        queue.append(i)
        processed[i] = True
        order.append(i)
        pbar.update(1)
        
        while queue:
            p = queue.popleft()
            if core_distances[p] > eps:
                continue
            
            neighbors = np.where((distance_matrix[p] <= eps) & (~processed))[0]
            if len(neighbors) == 0:
                continue
            
            for q in neighbors:
                new_reach = max(core_distances[p], distance_matrix[p, q])
                if reachability[q] == np.inf:
                    reachability[q] = new_reach
                    queue.append(q)
                    processed[q] = True
                    order.append(q)
                    pbar.update(1)
                elif new_reach < reachability[q]:
                    reachability[q] = new_reach
    
    pbar.close()
    return reachability, np.array(order)


def extract_clusters(reachability, order, xi=0.5):
    n_samples = len(reachability)
    print(f"\nStep 3/3: Extracting clusters (xi={xi})")
    
    labels = np.full(n_samples, -1)
    cluster_id = 0
    current_cluster = []
    
    reachability_clean = reachability.copy()
    finite_reach = reachability_clean[np.isfinite(reachability_clean)]
    max_finite = np.max(finite_reach) if len(finite_reach) > 0 else 1.0
    reachability_clean[np.isinf(reachability_clean)] = max_finite + 1.0
    reachability_diff = np.diff(reachability_clean[order])
    
    pbar = tqdm(total=n_samples, desc="Identifying clusters", unit="sample")
    for i in range(n_samples):
        idx = order[i]
        current_reach = reachability_clean[idx]
        
        if i == 0:
            current_cluster.append(idx)
            pbar.update(1)
            continue
        
        if current_reach < 1e-10:
            rel_diff = 0.0
        else:
            rel_diff = abs(reachability_diff[i-1]) / current_reach
        
        if rel_diff > xi and len(current_cluster) > 0:
            if len(current_cluster) >= 1:
                labels[np.array(current_cluster)] = cluster_id
                cluster_id += 1
            current_cluster = [idx]
        else:
            current_cluster.append(idx)
        
        pbar.update(1)
    
    if len(current_cluster) > 0:
        labels[np.array(current_cluster)] = cluster_id
    
    pbar.close()
    noise_ratio = (np.sum(labels==-1)/n_samples)*100
    print(f"Extracted {cluster_id} clusters (noise ratio: {noise_ratio:.2f}%)")
    return labels


def cluster_unique_sequences(data, eps, min_samples=3, xi=0.5, n_jobs=-1):
    n_unique = data['n_groups']
    distance_matrix = data['distance_matrix'][:n_unique, :n_unique]
    neighbor_counts = data['neighbor_counts']
    
    print("===== Starting OPTICS Clustering =====")
    print(f"Params: eps={eps}, min_samples={min_samples}, xi={xi}, n_jobs={n_jobs}")
    print(f"Total unique groups: {n_unique:,}")
    
    core_distances = parallel_core_distance(distance_matrix, min_samples, n_jobs)
    is_core = core_distances <= eps
    core_count = np.sum(is_core)
    print(f"Core points identified: {core_count:,} ({core_count/n_unique*100:.2f}%)\n")
    
    if core_count == 0:
        print("Warning: No core points found! All groups marked as noise.")
        return {
            'labels': np.full(n_unique, -1),
            'cluster_stats': {},
            'is_core': is_core,
            'reachability': np.full(n_unique, np.inf)
        }
    
    reachability, order = optics_ordered_queue(distance_matrix, core_distances, min_samples, eps)
    labels = extract_clusters(reachability, order, xi)
    
    cluster_stats = defaultdict(lambda: {'group_count': 0, 'sample_count': 0, 'block_dist': {0:0,1:0,2:0}})
    group_block_dist = data['group_block_dist']
    group_ids = data['group_ids']
    group_sizes = data['group_sizes']
    
    for group_idx, label in enumerate(labels):
        if label != -1:
            cluster_stats[label]['group_count'] += 1
            cluster_stats[label]['sample_count'] += group_sizes[group_idx]
            gid = group_ids[group_idx]
            current_group_block = group_block_dist[gid]
            for b_idx in [0,1,2]:
                cluster_stats[label]['block_dist'][b_idx] += current_group_block[b_idx]
    
    n_clusters = len(cluster_stats)
    n_noise = np.sum(labels == -1)
    total_clustered_samples = sum(stat['sample_count'] for stat in cluster_stats.values())
    
    print(f"\n===== Clustering Results Summary =====")
    print(f"- Total clusters: {n_clusters}")
    print(f"- Noise groups: {n_noise:,} ({n_noise/n_unique*100:.2f}%)")
    print(f"- Clustered groups: {sum(stat['group_count'] for stat in cluster_stats.values()):,}")
    print(f"- Clustered original samples: {total_clustered_samples:,}")
    
    return {
        'labels': labels,
        'cluster_stats': cluster_stats,
        'is_core': is_core,
        'reachability': reachability,
        'order': order
    }


# -------------------------- 5. 可视化与主函数（新增距离直方图） --------------------------
def plot_distance_histogram(distance_matrix, upper_tri_mask, save_path, max_distance=1.0, n_bins=50, sample_ratio=0.1):
    """
    绘制序列对距离的直方图
    
    参数:
        distance_matrix: 距离矩阵
        upper_tri_mask: 上三角矩阵掩码（用于提取非重复的距离对）
        save_path: 保存路径
        max_distance: 最大距离范围（超过此值的距离将被忽略）
        n_bins: 直方图分箱数
        sample_ratio: 采样比例（数据量大时使用，0.1表示10%）
    """
    print("\nGenerating distance histogram...")
    
    # 提取上三角部分的距离（排除对角线）
    distances = distance_matrix[upper_tri_mask]
    
    # 过滤超出最大距离范围的值
    distances = distances[distances <= max_distance]
    
    # 数据量大时进行采样，避免内存问题
    if len(distances) > 1_000_000 and sample_ratio < 1.0:
        sample_size = int(len(distances) * sample_ratio)
        np.random.seed(42)  # 固定随机种子，保证结果可复现
        distances = np.random.choice(distances, size=sample_size, replace=False)
        print(f"Sampled {sample_size:,} distances from {len(distances):,} total pairs")
    
    # 创建直方图
    plt.figure(figsize=(10, 6))
    n, bins, patches = plt.hist(
        distances, 
        bins=n_bins, 
        density=True, 
        alpha=0.7, 
        color='#1f77b4'
    )
    
    # 添加统计信息
    mean_dist = np.mean(distances)
    median_dist = np.median(distances)
    plt.axvline(mean_dist, color='r', linestyle='dashed', linewidth=1, 
                label=f'Mean: {mean_dist:.4f}')
    plt.axvline(median_dist, color='g', linestyle='dashed', linewidth=1, 
                label=f'Median: {median_dist:.4f}')
    
    # 设置标题和标签
    plt.title('Distribution of Pairwise Distances Between Sequences', fontsize=14, pad=20)
    plt.xlabel('Distance', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.xlim(0, max_distance)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    # 保存图像
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Distance histogram saved to: {save_path}")


def prepare_visualization_data(data, clustering_result):
    labels = clustering_result['labels']
    order = clustering_result['order']
    groups = data['groups']
    group_ids = data['group_ids']
    group_sizes = data['group_sizes']
    n_unique = data['n_groups']
    cluster_stats = clustering_result['cluster_stats']
    
    # 筛选“样本数＞1的有效簇ID”
    valid_cluster_ids = [
        cluster_id for cluster_id, stats in cluster_stats.items()
        if stats['sample_count'] > 1
    ]
    if len(valid_cluster_ids) == 0:
        print("Warning: No valid clusters (all clusters have only 1 sample)")
        return np.array([]), np.array([])
    
    # 筛选属于有效簇的组索引
    non_noise_mask = labels != -1
    valid_cluster_mask = np.isin(labels, valid_cluster_ids)
    final_valid_mask = non_noise_mask & valid_cluster_mask
    valid_group_indices = np.where(final_valid_mask)[0]
    
    if len(valid_group_indices) == 0:
        print("Warning: No valid groups for visualization")
        return np.array([]), np.array([])
    
    # 排序逻辑
    # valid_labels = labels[final_valid_mask]
    # valid_order = np.argsort(np.argsort(order))[final_valid_mask]
    # sorted_idx = np.lexsort((valid_order, valid_labels))
    # sorted_group_indices = valid_group_indices[sorted_idx]
    sorted_group_indices = [idx for idx in order if idx in valid_group_indices]
    
    # 生成筛选后的序列和block_idx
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
    
    # 打印筛选信息
    total_valid_samples = len(all_sequences)
    total_valid_clusters = len(valid_cluster_ids)
    print(f"Filtered visualization data: {total_valid_samples:,} samples from {total_valid_clusters:,} clusters (excluded {len(cluster_stats)-total_valid_clusters} single-sample clusters)")
    
    return np.array(all_sequences), np.array(all_block_idx)


def plot_binary_heatmap(sequences, block_idx, title, save_path):
    if len(sequences) == 0:
        print("Warning: No sequences to plot")
        return
    
    # 三种块的颜色配置
    color_map = {
        0: {'online': '#850e35', 'offline': '#feffef'},
        1: {'online': '#015697', 'offline': '#feffef'},
        2: {'online': '#01847c', 'offline': '#feffef'}
    }
    
    seq_len = sequences.shape[1]
    n_seq = sequences.shape[0]
    img = np.zeros((seq_len, n_seq, 3), dtype=np.uint8)
    
    # 逐序列、逐时间点填充颜色
    for seq_idx in tqdm(range(n_seq), desc="Generating colored heatmap", unit="seq"):
        b_idx = block_idx[seq_idx]
        seq = sequences[seq_idx]
        for time_idx in range(seq_len):
            status = seq[time_idx]
            color_hex = color_map[b_idx]['online'] if status == 1 else color_map[b_idx]['offline']
            img[time_idx, seq_idx] = np.array([int(color_hex[i:i+2], 16) for i in (1, 3, 5)])
    
    # 绘制图像
    plt.figure(figsize=(40, 6))
    plt.imshow(img, aspect='auto', interpolation='none')
    
    # plt.title(title, fontsize=15, pad=20)
    plt.xlabel('Sorted Sequences (Same Patterns Clustered, Excluded Single-Sample Clusters)', fontsize=20, labelpad=10)
    plt.ylabel('Time Points (240 = 10 Days)', fontsize=20, labelpad=10)
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=color_map[0]['online'], label='Block0 (Online)'),
        Patch(facecolor=color_map[0]['offline'], label='Block0 (Offline)'),
        Patch(facecolor=color_map[1]['online'], label='Block1 (Online)'),
        Patch(facecolor=color_map[1]['offline'], label='Block1 (Offline)'),
        Patch(facecolor=color_map[2]['online'], label='Block2 (Online)'),
        Patch(facecolor=color_map[2]['offline'], label='Block2 (Offline)')
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.2, 1), fontsize=30)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Heatmap saved to: {save_path}")


def print_smallest_10_clusters(cluster_stats):
    """打印簇内数量最少的前十簇信息"""
    if len(cluster_stats) == 0:
        print("No valid clusters to print")
        return
    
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
        sample_note = "(Single-sample, excluded in plot)" if stats['sample_count'] == 1 else ""
        print(f"{rank:<4} {cluster_id:<10} {stats['sample_count']:<12} {stats['group_count']:<12} "
              f"{stats['block_dist'][0]:<12} {stats['block_dist'][1]:<12} {stats['block_dist'][2]:<12} {sample_note}")
    print()
def plot_distance_distribution(distance_matrix, save_path, output_dir):
    """
    复用你提供的距离分布直方图逻辑，适配原有代码的变量和场景
    参数:
        distance_matrix: 已构建好的距离矩阵（来自precomputed_data）
        save_path: 直方图保存路径（含文件名）
        output_dir: 输出目录（确保目录存在）
    """
    n_groups = distance_matrix.shape[0]
    print("\nGenerating sequence distance distribution histogram...")
    
    # 1. 提取距离矩阵的上三角元素（排除对角线自身距离，避免重复计算）
    upper_triangle_mask = np.triu(np.ones((n_groups, n_groups), dtype=bool), k=1)
    distance_values = distance_matrix[upper_triangle_mask]
    
    # 2. 过滤无效值（排除接近0的微小值，避免未填充的0或计算误差）
    valid_distance_values = distance_values[distance_values > 1e-6]
    
    # 3. 处理无有效距离的极端情况
    if len(valid_distance_values) == 0:
        print("Warning: No valid distance values found! Check CSV and group_info matching.")
        return None
    
    # 4. 计算关键统计量（用于标注和后续聚类参数参考）
    distance_stats = {
        "Min": np.min(valid_distance_values),
        "Max": np.max(valid_distance_values),
        "Mean": np.mean(valid_distance_values),
        "Median": np.median(valid_distance_values),
        "25% Percentile": np.percentile(valid_distance_values, 25),
        "75% Percentile": np.percentile(valid_distance_values, 75),
        "90% Percentile": np.percentile(valid_distance_values, 90)
    }
    
    # 5. 打印距离统计结果（与你代码的输出格式一致）
    print("\n===== Sequence Distance Distribution Statistics =====")
    for key, val in distance_stats.items():
        print(f"{key}: {val:.6f}")
    
    # 6. 绘制直方图（复用你的画法：蓝色柱状图+红色中位数线+橙色分位数线）
    plt.figure(figsize=(10, 4))
    # 绘制直方图：alpha=0.7增加透明度，edgecolor=black让柱子边界更清晰
    plt.hist(
        valid_distance_values, 
        bins=50,          # 分箱数，可根据数据量调整（50是通用选择）
        alpha=0.7, 
        color='skyblue',  # 浅蓝色，与你代码一致
        edgecolor='black'
    )
    
    # 添加中位数参考线（红色虚线）
    plt.axvline(
        distance_stats["Median"], 
        color='red', 
        linestyle='--', 
        label=f'Median: {distance_stats["Median"]:.4f}'
    )
    
    # 添加75%分位数参考线（橙色虚线，帮助判断eps）
    plt.axvline(
        distance_stats["75% Percentile"], 
        color='orange', 
        linestyle='--', 
        label=f'75% Percentile: {distance_stats["75% Percentile"]:.4f}'
    )
    
    # 全英文标签（适配去中文设置）
    plt.xlabel('Sequence Distance (1 - Correlation Coefficient)',fontsize=20)  # 距离定义说明
    plt.ylabel('Frequency',fontsize=20)
    # plt.title('Sequence Distance Distribution Histogram')
    plt.legend()  # 显示参考线标签
    
    # 保存图片（确保目录存在）
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Distance distribution histogram saved to: {save_path}")
    
    # 返回统计量，方便后续聚类参数（如eps）自动调整
    return distance_stats

def main():
    # 路径配置
    input_file = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_2024_2025.txt")
    group_info_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/group_info_2024_2025.json")
    distance_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/group_distance_2024_2025.csv")
    output_dir = os.path.join(BASE_DIR, "feature_attract/time_feature/heatmaps_optics")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 并行解析时间序列
    relay_ids = parse_time_sequences(input_file, n_jobs=-1)
    print(f"Successfully parsed {len(relay_ids):,} relays' time sequences\n")
    
    # 2. 并行加载预计算数据（含group_block_dist）
    precomputed_data = load_precomputed_data(group_info_path, distance_path, n_jobs=-1)
    n_unique = precomputed_data['n_groups']
    group_sizes = precomputed_data['group_sizes']
    print(f"Loaded {n_unique:,} unique sequence groups\n")

    # -------------------------- 新增：调用距离分布直方图函数 --------------------------
    # 准备直方图保存路径（与热力图同一目录）
    hist_output_dir = output_dir  # 复用热力图的输出目录
    hist_save_path = os.path.join(hist_output_dir, "sequence_distance_distribution.png")

    # 调用复用的直方图函数，传入距离矩阵
    distance_stats = plot_distance_distribution(
        distance_matrix=precomputed_data['distance_matrix'],  # 原有代码中的距离矩阵
        save_path=hist_save_path,
        output_dir=hist_output_dir
    )
    # ----------------------------------------------------------------------------------
    
    # 3. 打印TOP10组
    print("===== Top 10 Unique Groups by Sample Count =====")
    top10_idx = np.argsort(group_sizes)[::-1][:10]
    print(f"{'Rank':<4} {'Group ID':<8} {'Sample Count':<12}")
    print("-" * 30)
    for rank, idx in enumerate(top10_idx, 1):
        gid = precomputed_data['group_ids'][idx]
        size = group_sizes[idx]
        print(f"{rank:<4} {gid:<8} {size:<12}")
    print()
    
    # 4. 聚类参数
    eps = 0.75
    min_samples = 3
    xi = 0.5
    n_jobs = -1
    
    # 5. 执行聚类
    clustering_result = cluster_unique_sequences(
        precomputed_data,
        eps=eps,
        min_samples=min_samples,
        xi=xi,
        n_jobs=n_jobs
    )
    
    # 6. 打印最小簇
    print_smallest_10_clusters(clustering_result['cluster_stats'])
    
    # 7. 生成彩色热力图
    print("\n===== Preparing Visualization =====")
    visualization_seq, visualization_block = prepare_visualization_data(precomputed_data, clustering_result)
    if len(visualization_seq) > 0:
        heatmap_title = (
            f"OPTICS Clustering Result (eps={eps}, min_samples={min_samples}, xi={xi})\n"
            f"Clustered Samples: {len(visualization_seq):,}, Clusters: {len([c for c in clustering_result['cluster_stats'].values() if c['sample_count']>1])} "
        )
        heatmap_path = os.path.join(output_dir, "optics_clustering_color_heatmap_no_single.png")
        plot_binary_heatmap(visualization_seq, visualization_block, heatmap_title, heatmap_path)
    else:
        print("No valid visualization data (all clusters are single-sample)")
    
    print("\n===== All Tasks Completed Successfully =====")


if __name__ == "__main__":
    main()
