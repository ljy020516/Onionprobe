import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import os
import json
import pandas as pd
from tqdm import tqdm
from collections import defaultdict, deque
from joblib import Parallel, delayed
import numba
from functools import partial
import argparse

# 配置多线程（使用所有可用CPU核心）
numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)

# 设置中文字体（如需可视化可保留）
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "Arial Unicode MS"]
plt.rcParams['axes.unicode_minus'] = False


# -------------------------- 1. 复用绘图代码：预计算数据加载（CSV+JSON） --------------------------
def parse_line_time_seq(line):
    """绘图代码中的时间序列解析（用于获取所有中继ID）"""
    line = line.strip()
    if not line or line.startswith('#'):
        return None
    parts = line.split('\t')
    if len(parts) != 2:
        return None
    relay_id, seq_str = parts
    try:
        seq = eval(seq_str)
        if len(seq) == 720:  # 适配720长度序列（分3个240块）
            return relay_id
    except:
        return None


def parse_time_sequences_all(file_path, n_jobs=-1):
    """获取所有有效中继ID（用于初始化特征字典）"""
    print("Reading all valid relay IDs...")
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
    
    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(parse_line_time_seq)(line) for line in lines
    )
    
    relay_ids = [rid for rid in results if rid is not None]
    return np.array(relay_ids)


def process_distance_chunk(chunk, group_ids, group_id_to_idx):
    """绘图代码中的距离块处理（并行构建距离矩阵）"""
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


def load_precomputed_data(group_info_path, distance_path, n_jobs=-1):
    """
    完全复用绘图代码：从JSON（分组信息）和CSV（距离）加载数据
    返回：分组信息、距离矩阵、group与relay/block的映射
    """
    # 1. 加载group_info（含每个group的members、block_idx、representative序列）
    with open(group_info_path, 'r', encoding='utf-8') as f:
        group_info = json.load(f)
    
    group_ids = [int(gid) for gid in group_info.keys()]
    group_ids_sorted = sorted(group_ids)
    n_groups = len(group_ids_sorted)
    group_id_to_idx = {gid: idx for idx, gid in enumerate(group_ids_sorted)}
    
    # 2. 解析group信息，建立关键映射：
    # - group_id → 包含的(relay_id, block_idx)
    # - group_id → 序列长度、样本数
    groups = {}
    group_sizes = []  # 每个group的样本数（含重复）
    unique_sequences = []  # 每个group的代表序列
    group_block_mapping = defaultdict(list)  # group_id → [(relay_id, block_idx)]
    relay_group_mapping = defaultdict(list)  # relay_id → [(group_id, block_idx)]
    
    for idx, gid in enumerate(group_ids_sorted):
        gid_str = str(gid)
        group_data = group_info[gid_str]
        
        # 存储group基础信息
        groups[gid] = {
            'size': group_data['size'],
            'representative': np.array(group_data['representative']),
            'members': group_data['members']
        }
        group_sizes.append(group_data['size'])
        unique_sequences.append(np.array(group_data['representative']))
        
        # 建立group与relay/block的双向映射
        for member in group_data['members']:
            relay_id = member['relay_id']  # 假设group_info的member含relay_id（如无需调整字段名）
            block_idx = member['block_idx']  # 0/1/2（对应3个240块）
            group_block_mapping[gid].append((relay_id, block_idx))
            relay_group_mapping[relay_id].append((gid, block_idx))
    
    # 3. 从CSV加载距离矩阵（完全复用绘图代码的并行逻辑）
    print("Loading precomputed distance data (from CSV)...")
    distance_matrix = np.zeros((n_groups, n_groups), dtype=np.float64)
    chunk_size = 1_000_000
    total_valid = 0
    
    chunks = list(tqdm(
        pd.read_csv(distance_path, chunksize=chunk_size),
        desc="Loading CSV distance chunks",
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
    
    # 4. 补充距离统计（与绘图代码一致，可选保留）
    valid_matrix = distance_matrix[:n_groups, :n_groups]
    upper_tri_mask = np.triu(np.ones_like(valid_matrix, dtype=bool), k=1)
    indices = np.where(upper_tri_mask)
    total_pairs = len(indices[0])
    
    return {
        'groups': groups,  # 分组基础信息
        'group_sizes': np.array(group_sizes),  # 分组样本数
        'unique_sequences': np.array(unique_sequences),  # 分组代表序列
        'distance_matrix': distance_matrix,  # 从CSV构建的距离矩阵
        'n_groups': n_groups,  # 分组总数
        'group_ids': group_ids_sorted,  # 排序后的group_id
        'group_id_to_idx': group_id_to_idx,  # group_id→矩阵索引
        'group_block_mapping': group_block_mapping,  # group→(relay, block)
        'relay_group_mapping': relay_group_mapping,  # relay→(group, block)
        'upper_tri_mask': upper_tri_mask  # 上三角掩码（用于直方图）
    }


# -------------------------- 2. 复用绘图代码：OPTICS聚类逻辑 --------------------------
@numba.njit(fastmath=True)
def compute_core_distance(distances, min_samples):
    """绘图代码中的核心距离计算"""
    if len(distances) < min_samples:
        return np.inf
    sorted_dists = np.sort(distances)
    return sorted_dists[min_samples - 1]


def parallel_core_distance(distance_matrix, min_samples, n_jobs=-1):
    """绘图代码中的并行核心距离计算"""
    n_samples = distance_matrix.shape[0]
    print(f"\nStep 1/3: Calculating core distances (total {n_samples} groups)")
    
    core_distances = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(compute_core_distance)(distance_matrix[i], min_samples)
        for i in range(n_samples)
    )
    return np.array(core_distances)


def optics_ordered_queue(distance_matrix, core_distances, min_samples, eps):
    """绘图代码中的OPTICS队列处理"""
    n_samples = distance_matrix.shape[0]
    reachability = np.full(n_samples, np.inf)
    processed = np.full(n_samples, False)
    order = []
    
    print(f"\nStep 2/3: Processing ordered queue (total {n_samples} groups)")
    pbar = tqdm(total=n_samples, desc="Processing groups", unit="group")
    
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
    """绘图代码中的簇提取逻辑"""
    n_samples = len(reachability)
    print(f"\nStep 3/3: Extracting clusters (xi={xi})")
    
    labels = np.full(n_samples, -1)  # -1=噪声
    cluster_id = 0
    current_cluster = []
    
    reachability_clean = reachability.copy()
    finite_reach = reachability_clean[np.isfinite(reachability_clean)]
    max_finite = np.max(finite_reach) if len(finite_reach) > 0 else 1.0
    reachability_clean[np.isinf(reachability_clean)] = max_finite + 1.0
    reachability_diff = np.diff(reachability_clean[order])
    
    pbar = tqdm(total=n_samples, desc="Identifying clusters", unit="group")
    for i in range(n_samples):
        idx = order[i]
        current_reach = reachability_clean[idx]
        
        if i == 0:
            current_cluster.append(idx)
            pbar.update(1)
            continue
        
        rel_diff = abs(reachability_diff[i-1]) / current_reach if current_reach > 1e-10 else 0.0
        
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
    """绘图代码中的聚类主函数（基于group）"""
    n_unique = data['n_groups']
    distance_matrix = data['distance_matrix'][:n_unique, :n_unique]
    
    print("===== Starting OPTICS Clustering (from CSV distance) =====")
    print(f"Params: eps={eps}, min_samples={min_samples}, xi={xi}, n_jobs={n_jobs}")
    print(f"Total unique groups: {n_unique:,}")
    
    # 计算核心距离
    core_distances = parallel_core_distance(distance_matrix, min_samples, n_jobs)
    is_core = core_distances <= eps
    core_count = np.sum(is_core)
    print(f"Core groups identified: {core_count:,} ({core_count/n_unique*100:.2f}%)\n")
    
    if core_count == 0:
        print("Warning: No core groups found! All groups marked as noise.")
        return {
            'labels': np.full(n_unique, -1),  # group的聚类标签
            'cluster_stats': {},
            'is_core': is_core,
            'reachability': np.full(n_unique, np.inf),
            'order': np.array([])
        }
    
    # 执行OPTICS聚类
    reachability, order = optics_ordered_queue(distance_matrix, core_distances, min_samples, eps)
    labels = extract_clusters(reachability, order, xi)
    
    # 统计簇信息（含每个簇的样本数、块分布）
    cluster_stats = defaultdict(lambda: {
        'group_count': 0,  # 簇内group数量
        'sample_count': 0,  # 簇内总样本数（含重复）
        'block_dist': {0:0, 1:0, 2:0}  # 簇内各块样本数
    })
    group_block_mapping = data['group_block_mapping']
    group_ids = data['group_ids']
    group_sizes = data['group_sizes']
    
    for group_idx, label in enumerate(labels):
        if label == -1:
            continue
        gid = group_ids[group_idx]
        # 更新簇统计
        cluster_stats[label]['group_count'] += 1
        cluster_stats[label]['sample_count'] += group_sizes[group_idx]
        # 更新块分布
        for _, block_idx in group_block_mapping[gid]:
            cluster_stats[label]['block_dist'][block_idx] += 1
    
    return {
        'labels': labels,  # group→簇标签（-1=噪声）
        'cluster_stats': cluster_stats,  # 簇统计信息
        'is_core': is_core,
        'reachability': reachability,
        'order': order,
        'core_distances': core_distances
    }


# -------------------------- 3. 特征提取（与原特征代码格式一致） --------------------------
def compute_cluster_features(data, clustering_result):
    """
    计算6维特征（与原特征代码逻辑一致）：
    [簇内样本数, 簇直径, 平均距离, 距离标准差, 到中心距离, 与最近簇距离]
    """
    # 1. 基础数据准备
    group_ids = data['group_ids']
    group_id_to_idx = data['group_id_to_idx']
    n_groups = data['n_groups']
    distance_matrix = data['distance_matrix']
    unique_sequences = data['unique_sequences']
    group_sizes = data['group_sizes']
    cluster_labels = clustering_result['labels']  # group的簇标签
    cluster_stats = clustering_result['cluster_stats']
    
    # 初始化特征矩阵（group×6）
    features = np.full((n_groups, 6), -1.0)  # 默认-1（噪声/单样本簇）
    clusters = [cid for cid in cluster_stats.keys() if cid != -1]
    
    # 2. 为每个有效簇（样本数>1）计算特征
    for cluster_id in clusters:
        # 跳过单样本簇
        if cluster_stats[cluster_id]['sample_count'] <= 1:
            continue
        
        # 找到该簇的所有group索引
        cluster_group_indices = np.where(cluster_labels == cluster_id)[0]
        if len(cluster_group_indices) == 0:
            continue
        
        # 簇内样本数（特征1）
        features[cluster_group_indices, 0] = cluster_stats[cluster_id]['sample_count']
        
        # 簇直径（特征2：簇内最大距离）
        if len(cluster_group_indices) > 1:
            sub_dist_matrix = distance_matrix[np.ix_(cluster_group_indices, cluster_group_indices)]
            features[cluster_group_indices, 1] = np.max(sub_dist_matrix)
        else:
            features[cluster_group_indices, 1] = 0.0
        
        # 平均距离（特征3）和标准差（特征4）
        if len(cluster_group_indices) > 1:
            triu_mask = np.triu_indices(len(cluster_group_indices), k=1)
            triu_dists = sub_dist_matrix[triu_mask]
            features[cluster_group_indices, 2] = np.mean(triu_dists)
            features[cluster_group_indices, 3] = np.std(triu_dists)
        else:
            features[cluster_group_indices, 2] = 0.0
            features[cluster_group_indices, 3] = 0.0
        
        # 到簇中心距离（特征5：L2距离）
        cluster_sequences = unique_sequences[cluster_group_indices]
        cluster_center = np.mean(cluster_sequences, axis=0)
        for idx in cluster_group_indices:
            features[idx, 4] = np.linalg.norm(unique_sequences[idx] - cluster_center)
        
        # 与最近簇距离（特征6）
        other_clusters = [cid for cid in clusters if cid != cluster_id]
        if other_clusters:
            for idx in cluster_group_indices:
                min_dist = np.inf
                # 遍历其他簇的所有group
                for other_cid in other_clusters:
                    other_group_indices = np.where(cluster_labels == other_cid)[0]
                    if len(other_group_indices) == 0:
                        continue
                    # 计算当前group到其他簇所有group的最小距离
                    dists_to_other = distance_matrix[idx, other_group_indices]
                    current_min = np.min(dists_to_other)
                    if current_min < min_dist:
                        min_dist = current_min
                features[idx, 5] = min_dist if min_dist != np.inf else np.nan
        else:
            features[cluster_group_indices, 5] = np.nan  # 仅1个簇时无其他簇
    
    # 3. 噪声组特征（保持-1，仅更新特征6：到最近簇距离）
    noise_group_indices = np.where(cluster_labels == -1)[0]
    for idx in noise_group_indices:
        min_dist = np.inf
        for cluster_id in clusters:
            cluster_group_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_group_indices) == 0:
                continue
            dists_to_cluster = distance_matrix[idx, cluster_group_indices]
            current_min = np.min(dists_to_cluster)
            if current_min < min_dist:
                min_dist = current_min
        features[idx, 5] = min_dist if min_dist != np.inf else np.nan
    
    # 4. 建立group_id→特征的映射
    group_feature_mapping = {}
    for group_idx, gid in enumerate(group_ids):
        group_feature_mapping[gid] = features[group_idx].tolist()
    
    return group_feature_mapping


def map_features_to_relays(data, clustering_result, group_feature_mapping, all_relay_ids):
    """
    将group特征映射到每个中继的每个块，遵循规则：
    - 未参与聚类（全0/全1，不在relay_group_mapping中）：-2
    - 噪声组/单样本簇：-1
    - 有效簇（样本数>1）：计算的6维特征
    """
    # 1. 基础数据准备
    relay_group_mapping = data['relay_group_mapping']  # relay→[(group_id, block_idx)]
    cluster_stats = clustering_result['cluster_stats']
    group_ids = data['group_ids']
    group_id_to_idx = data['group_id_to_idx']
    cluster_labels = clustering_result['labels']
    
    # 2. 初始化中继特征字典（与原特征代码格式一致）
    relay_features = {
        rid: {"time_feature": [[-2.0 for _ in range(6)] for _ in range(3)]} 
        for rid in all_relay_ids
    }
    
    # 3. 遍历每个中继，分配特征
    for relay_id in tqdm(all_relay_ids, desc="Mapping features to relays"):
        # 跳过无group映射的中继（全0/全1，保持-2）
        if relay_id not in relay_group_mapping:
            continue
        
        # 遍历该中继的所有(group, block)组合
        for (gid, block_idx) in relay_group_mapping[relay_id]:
            # 获取该group的簇标签
            group_idx = group_id_to_idx[gid]
            cluster_label = cluster_labels[group_idx]
            
            # 规则1：噪声组（标签-1）→ 特征-1
            if cluster_label == -1:
                relay_features[relay_id]["time_feature"][block_idx] = [-1.0]*6
                continue
            
            # 规则2：单样本簇（样本数≤1）→ 特征-1
            if cluster_stats[cluster_label]['sample_count'] <= 1:
                relay_features[relay_id]["time_feature"][block_idx] = [-1.0]*6
                continue
            
            # 规则3：有效簇 → 分配计算的特征
            relay_features[relay_id]["time_feature"][block_idx] = group_feature_mapping[gid]
    
    return relay_features


# -------------------------- 4. 主函数（整合所有逻辑） --------------------------
def main(input_time_seq_file, group_info_path, distance_path, output_feature_file):
    # -------------------------- 路径配置（请根据实际情况调整） --------------------------
    # input_time_seq_file = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_last720_2025.txt")  # 720长度序列文件（获取所有中继ID）
    # group_info_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/240block_group_info_2025.json")  # 绘图代码的group_info
    # distance_path = os.path.join(BASE_DIR, "feature_attract/time_feature/group_distances/240block_group_distances_2025.csv")  # 绘图代码的CSV距离文件
    # output_dir = os.path.join(BASE_DIR, "feature_attract/time_feature")
    # output_feature_file = os.path.join(output_dir, "relay_mixed_cluster_features_2025.json")  # 与原特征代码一致的输出文件
    # os.makedirs(output_dir, exist_ok=True)
    
    # -------------------------- 步骤1：获取所有有效中继ID --------------------------
    all_relay_ids = parse_time_sequences_all(input_time_seq_file, n_jobs=-1)
    print(f"Total valid relays: {len(all_relay_ids):,}\n")
    
    # -------------------------- 步骤2：复用绘图代码加载预计算数据（CSV+JSON） --------------------------
    precomputed_data = load_precomputed_data(group_info_path, distance_path, n_jobs=-1)
    print(f"Loaded {precomputed_data['n_groups']:,} unique groups\n")
    
    # -------------------------- 步骤3：复用绘图代码执行OPTICS聚类 --------------------------
    # 聚类参数（与绘图代码一致）
    eps = 0.1
    min_samples = 3
    xi = 0.5
    n_jobs = -1
    
    clustering_result = cluster_unique_sequences(
        data=precomputed_data,
        eps=eps,
        min_samples=min_samples,
        xi=xi,
        n_jobs=n_jobs
    )
    
    # -------------------------- 步骤4：计算特征（与原特征代码逻辑一致） --------------------------
    print("\nComputing cluster features...")
    group_feature_mapping = compute_cluster_features(precomputed_data, clustering_result)
    
    # -------------------------- 步骤5：将特征映射到中继，生成最终格式 --------------------------
    print("\nMapping features to each relay's blocks...")
    relay_features = map_features_to_relays(
        data=precomputed_data,
        clustering_result=clustering_result,
        group_feature_mapping=group_feature_mapping,
        all_relay_ids=all_relay_ids
    )
    
    # -------------------------- 步骤6：保存结果（与原特征代码格式一致） --------------------------
    with open(output_feature_file, 'w', encoding='utf-8') as f:
        json.dump(relay_features, f, ensure_ascii=False, indent=2)
    
    # -------------------------- 步骤7：打印统计信息 --------------------------
    print(f"\n===== Feature Extraction Summary =====")
    print(f"Output file: {output_feature_file}")
    
    # 统计特征值分布
    feature_stats = defaultdict(int)
    for rid in all_relay_ids:
        for block_idx in range(3):
            feat_first_val = relay_features[rid]["time_feature"][block_idx][0]
            if feat_first_val == -2.0:
                feature_stats["未参与聚类（全0/全1）"] += 1
            elif feat_first_val == -1.0:
                feature_stats["噪声/单样本簇"] += 1
            else:
                feature_stats["有效簇（计算特征）"] += 1
    
    print(f"\nFeature status distribution (total {len(all_relay_ids)*3} block-feature pairs):")
    for status, count in feature_stats.items():
        print(f"- {status}: {count} ({count/(len(all_relay_ids)*3)*100:.2f}%)")
    
    print("\n===== All Tasks Completed (Reused CSV+JSON Distance Logic) =====")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='提取时间序列聚类特征')
    parser.add_argument('--input_time_seq_file', type=str, required=True,
                        help='输入的720长度时间序列文件路径')
    parser.add_argument('--group_info_file', type=str, required=True,
                        help='分组信息JSON文件路径')
    parser.add_argument('--distance_file', type=str, required=True,
                        help='距离CSV文件路径')
    parser.add_argument('--output_feature_file', type=str, required=True,
                        help='输出特征JSON文件路径')
    
    args = parser.parse_args()
    
    main(args.input_time_seq_file, args.group_info_file, args.distance_file, args.output_feature_file)
