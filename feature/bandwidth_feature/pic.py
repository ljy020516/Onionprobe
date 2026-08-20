import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import json
import re
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime, timedelta
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from multiprocessing import Pool, cpu_count

# 配置参数
MALICIOUS_RELAYS_FILE = os.path.join(BASE_DIR, "feature_attract/set_feature/malicious_relays_result.txt")  # 恶意中继列表文件
BW_JSON_DIR = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/all_feature")  # 带宽数据目录
MAPPING_FILE_PATH = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/relay_time_fingerprint_mapping.txt")
OUTPUT_DIR = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/pic")
INSTITUTIONS = ["US1", "US2", "US3", "AT", "DE", "SE"]
BW_MEAN_INDEXES = [1, 8, 15, 22, 29, 36]

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 无GUI环境配置
plt.switch_backend('Agg')

def load_malicious_relays(file_path):
    """从文件中加载恶意中继列表"""
    malicious_ips = []
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                # 提取IP端口部分（第一个字段）
                parts = line.split('\t')
                if parts:
                    ip_port_underscore = parts[0]  # 格式如 "104.207.149.205_443"
                    # 将下划线替换为冒号
                    ip_port = ip_port_underscore.replace('_', ':')
                    malicious_ips.append(ip_port)
        
        print(f"从 {file_path} 加载了 {len(malicious_ips)} 个恶意中继")
        
        # 打印前几个中继作为示例
        if malicious_ips:
            print(f"恶意中继示例: {malicious_ips[:5]}")
        
        return malicious_ips
    except Exception as e:
        print(f"加载恶意中继文件失败: {e}")
        return []

def find_json_files(directory):
    """查找目录下所有JSON文件"""
    json_files = []
    for file in os.listdir(directory):
        if file.endswith('.json'):
            json_files.append(os.path.join(directory, file))
    return json_files

def inspect_bw_file(json_path):
    """检查带宽JSON文件的内容"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            relays_data = json.load(f)
        
        print(f"\n检查文件: {os.path.basename(json_path)}")
        print(f"包含 {len(relays_data)} 个中继")
        
        # 打印前几个中继的IP端口
        if relays_data:
            for i, relay in enumerate(relays_data[:3]):
                if 'ip_port' in relay:
                    print(f"  中继 {i+1}: {relay['ip_port']}")
                else:
                    print(f"  中继 {i+1}: 没有ip_port字段")
        
        return True
    except Exception as e:
        print(f"检查文件 {json_path} 失败: {e}")
        return False

def load_single_bw_file(args):
    """并行加载单个带宽JSON文件并筛选指定IP的中继"""
    json_path, target_ips = args
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            relays_data = json.load(f)
        
        # 筛选目标IP的中继数据
        matched_relays = {}
        for relay in relays_data:
            if 'ip_port' in relay and relay['ip_port'] in target_ips:
                matched_relays[relay['ip_port']] = relay
        
        # 如果没有找到匹配，打印一些调试信息
        if not matched_relays and relays_data:
            # 检查前几个中继的IP格式
            sample_ips = [relay['ip_port'] for relay in relays_data[:3] if 'ip_port' in relay]
            if sample_ips:
                print(f"文件 {os.path.basename(json_path)} 中的IP格式示例: {sample_ips}")
        
        print(f"从带宽文件 {os.path.basename(json_path)} 找到 {len(matched_relays)} 个匹配的中继")
        return matched_relays
    except Exception as e:
        print(f"处理带宽文件 {json_path} 时出错: {e}")
        return {}

def load_bw_data_parallel(malicious_ips, bw_json_files, max_workers=None):
    """使用多进程并行加载恶意中继的带宽数据"""
    if max_workers is None:
        max_workers = min(cpu_count(), len(bw_json_files))
    
    print(f"使用 {max_workers} 个工作进程加载 {len(bw_json_files)} 个带宽JSON文件")
    print(f"寻找 {len(malicious_ips)} 个恶意中继: {malicious_ips[:5]}...")
    
    # 首先检查几个文件的内容
    print("\n检查几个带宽文件的内容:")
    for i, json_file in enumerate(bw_json_files[:3]):
        inspect_bw_file(json_file)
    
    # 准备参数
    args_list = [(json_file, malicious_ips) for json_file in bw_json_files]
    
    with Pool(processes=max_workers) as pool:
        results = pool.map(load_single_bw_file, args_list)
    
    # 合并所有结果
    bw_data_map = {}
    for result in results:
        bw_data_map.update(result)
    
    print(f"成功加载 {len(bw_data_map)} 个恶意中继的带宽数据")
    
    # 如果没有找到任何匹配，尝试使用不同的IP格式
    if not bw_data_map and malicious_ips:
        print("\n尝试使用不同的IP格式进行匹配...")
        # 尝试使用下划线格式
        underscore_ips = [ip.replace(':', '_') for ip in malicious_ips]
        args_list_underscore = [(json_file, underscore_ips) for json_file in bw_json_files]
        
        with Pool(processes=max_workers) as pool:
            results_underscore = pool.map(load_single_bw_file, args_list_underscore)
        
        for result in results_underscore:
            bw_data_map.update(result)
        
        print(f"使用下划线格式后，成功加载 {len(bw_data_map)} 个恶意中继的带宽数据")
    
    return bw_data_map

def get_relay_time_range(ip_port, mapping_path):
    """获取中继的时间范围"""
    try:
        with open(mapping_path, 'r', encoding='utf-8') as f:
            content = f.read()
        relay_sections = re.split(r'-{100,}', content)
        for section in relay_sections:
            section = section.strip()
            if not section:
                continue
            if f"中继: {ip_port}" in section:
                range_match = re.search(r'30天共识范围: 从(.*?)到(.*?)$', section, re.MULTILINE)
                if range_match:
                    start_str, end_str = range_match.groups()
                    try:
                        start_time = datetime.strptime(start_str, '%Y-%m-%d-%H-%M-%S')
                        end_time = datetime.strptime(end_str, '%Y-%m-%d-%H-%M-%S')
                        return start_time, end_time
                    except Exception as e:
                        print(f"解析时间范围失败 {ip_port}: {e}")
        print(f"警告: 未找到中继 {ip_port} 的时间范围")
        return None
    except Exception as e:
        print(f"读取映射文件失败: {e}")
        return None

def extract_bw_mean_data(relay_data):
    """从带宽数据中提取均值数据"""
    if 'features' not in relay_data:
        print(f"错误: 中继 {relay_data.get('ip_port', '未知')} 没有 'features' 字段")
        return [], []
    
    features = relay_data['features']
    hourly_data = []
    valid_hour_indices = []
    
    for hour_idx, hour_features in enumerate(features):
        # 确保有足够的数据
        if len(hour_features) > max(BW_MEAN_INDEXES):
            bw_means = [hour_features[idx] for idx in BW_MEAN_INDEXES]
            # 保留包含非0值的小时数据（即使部分机构为0）
            if not all(v == 0 for v in bw_means):
                hourly_data.append(bw_means)
                valid_hour_indices.append(hour_idx)
    
    print(f"原始数据: {len(features)} 小时, 过滤后有效数据: {len(hourly_data)} 小时")
    return hourly_data, valid_hour_indices

def fill_zero_with_interp(data):
    data = np.array(data, dtype=np.float64)
    rows, cols = data.shape
    for col in range(cols):
        col_data = data[:, col]
        non_zero_idx = np.where(col_data != 0)[0]
        non_zero_vals = col_data[non_zero_idx]
        if len(non_zero_idx) < 2:
            continue
        interp_vals = np.interp(range(rows), non_zero_idx, non_zero_vals)
        data[:, col] = interp_vals
    data[data == 0] = np.nan
    return data

# ---------------------- 核心修改：底部所有线+多边形都落在z=0处 ----------------------
def create_3d_visualization(ip_port, time_range, bw_mean_data, valid_hour_indices, output_dir):
    if not bw_mean_data:
        print(f"跳过 {ip_port} - 无有效带宽数据")
        return False
    try:
        time_label = ""
        if time_range:
            start_time, end_time = time_range
            time_label = f"({start_time.strftime('%Y-%m-%d')} 至 {end_time.strftime('%Y-%m-%d')})"
        hours_count = len(bw_mean_data)
        if hours_count == 0:
            print("No valid data to visualize (all zeros)")
            return
        
        z_data = fill_zero_with_interp(bw_mean_data)
        non_zero_count = np.count_nonzero(~np.isnan(z_data))
        print(f"总有效数据点: {non_zero_count} (6个机构合计)")
        
        # 颜色条范围：仍基于实际带宽值（排除0），确保颜色映射精准
        flat_data = z_data[~np.isnan(z_data)].flatten()
        z_min = flat_data.min() if len(flat_data) > 0 else 0
        z_max = flat_data.max() if len(flat_data) > 0 else 1
        if z_min == z_max:
            z_min = z_min * 0.9
            z_max = z_max * 1.1
        norm = Normalize(vmin=z_min, vmax=z_max)  # 颜色条不随z=0变化
        cmap = plt.cm.viridis
        
        # 样式参数（保持不变）
        linewidth = 1.5
        line_alpha = 0.6
        face_alpha = 0.3
        
        fig = plt.figure(figsize=(22, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        for i, inst in enumerate(INSTITUTIONS):
            inst_bw = z_data[:, i]
            valid_mask = ~np.isnan(inst_bw)
            if not np.any(valid_mask):
                print(f"机构 {inst} 无有效数据，跳过绘图")
                continue
            
            # 1. 顶部折线点（实际带宽数据）
            x_top = np.full(hours_count, i)[valid_mask]
            y_top = np.arange(hours_count)[valid_mask]
            z_top = inst_bw[valid_mask]
            
            # 2. 底部所有点（统一设为z=0，核心修改）
            z_bottom = np.zeros_like(z_top)  # 底部z坐标=0
            x_bottom = x_top
            y_bottom = y_top
            
            # ---------------------- 绘制多边形内部（z=0为底，封闭填充） ----------------------
            verts = []
            for j in range(len(x_top) - 1):
                # 每个四边形顶点顺序：顶部左→顶部右→底部右→底部左（确保填充正确）
                vert = [
                    (x_top[j], y_top[j], z_top[j]),
                    (x_top[j+1], y_top[j+1], z_top[j+1]),
                    (x_bottom[j+1], y_bottom[j+1], z_bottom[j+1]),
                    (x_bottom[j], y_bottom[j], z_bottom[j])
                ]
                verts.append(vert)
            if verts:
                poly = Poly3DCollection(verts, cmap=cmap, norm=norm, alpha=face_alpha)
                poly.set_array(z_top[:-1])  # 颜色随顶部带宽值变化
                ax.add_collection(poly)
            
            # ---------------------- 绘制顶部折线 ----------------------
            top_points = np.array([x_top, y_top, z_top]).T.reshape(-1, 1, 3)
            top_segments = np.concatenate([top_points[:-1], top_points[1:]], axis=1)
            top_line = Line3DCollection(top_segments, cmap=cmap, norm=norm, 
                                       linewidth=linewidth, alpha=line_alpha)
            top_line.set_array(z_top[1:])
            ax.add_collection(top_line)
            
            # ---------------------- 绘制底部水平线（z=0） ----------------------
            bottom_points = np.array([x_bottom, y_bottom, z_bottom]).T.reshape(-1, 1, 3)
            bottom_segments = np.concatenate([bottom_points[:-1], bottom_points[1:]], axis=1)
            bottom_line = Line3DCollection(bottom_segments, cmap=cmap, norm=norm, 
                                          linewidth=1.5, alpha=line_alpha)
            bottom_line.set_array(z_top[:-1])  # 颜色与顶部对应段一致
            ax.add_collection(bottom_line)
            
            # ---------------------- 绘制两端垂直线（z=0为底） ----------------------
            # 起点垂直线（顶部起点 → z=0）
            start_vert = np.array([
                [x_top[0], y_top[0], z_top[0]],
                [x_bottom[0], y_bottom[0], z_bottom[0]]
            ]).reshape(-1, 1, 3)
            start_segment = np.concatenate([start_vert[:-1], start_vert[1:]], axis=1)
            start_line = Line3DCollection(start_segment, cmap=cmap, norm=norm, 
                                         linewidth=2.5, alpha=line_alpha)
            start_line.set_array(np.array([z_top[0]]))  # 颜色与顶部起点一致
            ax.add_collection(start_line)
            
            # 终点垂直线（顶部终点 → z=0）
            end_vert = np.array([
                [x_top[-1], y_top[-1], z_top[-1]],
                [x_bottom[-1], y_bottom[-1], z_bottom[-1]]
            ]).reshape(-1, 1, 3)
            end_segment = np.concatenate([end_vert[:-1], end_vert[1:]], axis=1)
            end_line = Line3DCollection(end_segment, cmap=cmap, norm=norm, 
                                       linewidth=2.5, alpha=line_alpha)
            end_line.set_array(np.array([z_top[-1]]))  # 颜色与顶部终点一致
            ax.add_collection(end_line)
            
            # ---------------------- 数据点和机构标签 ----------------------
            ax.scatter(x_top, y_top, z_top, c=z_top, cmap=cmap, norm=norm, s=10, alpha=line_alpha)
            last_idx = len(x_top) - 1
            ax.text(x_top[last_idx], y_top[last_idx], z_top[last_idx], inst, fontsize=16, color='black')
        
        # ---------------------- 颜色条与坐标轴 ----------------------
        # 颜色条：透明度与折线一致，范围匹配实际数据
        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array(flat_data)
        cbar = fig.colorbar(sm, ax=ax, shrink=0.7, aspect=12, alpha=line_alpha,pad=0.02)
        cbar.set_label('Bandwidth Value', rotation=270, labelpad=20, fontsize=18)
        
        # z轴从0开始，上限匹配数据最大值（确保图形完整显示）
        ax.set_zlim(0, z_max * 1.05)
        ax.set_zlabel('Bandwidth(bw_mean)', fontsize=18, labelpad=15)
        ax.tick_params(axis='z', labelsize=12)  # Z轴刻度字体
        
        # 其他坐标轴设置不变
        ax.set_xlim(-0.5, len(INSTITUTIONS)-0.5)
        ax.set_xticks(range(len(INSTITUTIONS)))
        ax.set_xticklabels(INSTITUTIONS, fontsize=12)
        ax.set_xlabel('Institution', fontsize=18, labelpad=15)
        ax.set_ylim(0, hours_count-1)
        ax.set_ylabel('Time (Hours)', fontsize=18, labelpad=15)
        tick_interval = max(1, hours_count // 8)
        ax.set_yticks(range(0, hours_count, tick_interval))
        ax.set_yticklabels([f'{h}h' for h in range(0, hours_count, tick_interval)], fontsize=12)
        
        # 标题与视角
        title = f'Relay {ip_port} Bandwidth Trends (6 Institutions) {time_label}\nTotal Valid Hours: {hours_count}'
        # plt.title(title, fontsize=14, pad=25)
        ax.view_init(elev=25, azim=45)
        
        # 保存图片
        plt.subplots_adjust(left=0.15, right=0.85, top=0.85, bottom=0.15)
        
        # 保存
        safe_ip_port = ip_port.replace(':', '_').replace('/', '_')
        filename = f"relay_bandwidth_malicious_{safe_ip_port}.png"
        output_path = os.path.join(output_dir, filename)
        plt.savefig(output_path, dpi=300, bbox_inches='tight',pad_inches=0.6)
        print(f"图片已保存: {output_path}")
        
        plt.close(fig)
        return True
        
    except Exception as e:
        print(f"创建可视化失败 {ip_port}: {e}")
        return False

def process_single_relay(args):
    """处理单个中继"""
    ip_port, relay_data, mapping_path, output_dir = args
    
    try:
        print(f"\n处理中继: {ip_port}")
        
        # 获取时间范围
        time_range = get_relay_time_range(ip_port, mapping_path)
        
        # 提取带宽数据
        bw_mean_data, valid_hour_indices = extract_bw_mean_data(relay_data)
        
        if not bw_mean_data:
            print(f"无有效带宽数据: {ip_port}")
            return False
        
        # 创建可视化
        return create_3d_visualization(ip_port, time_range, bw_mean_data, valid_hour_indices, output_dir)
        
    except Exception as e:
        print(f"处理中继失败 {ip_port}: {e}")
        return False

def process_relays_parallel(bw_data_map, mapping_path, output_dir, max_workers=None):
    """使用多进程并行处理所有中继的可视化"""
    if max_workers is None:
        max_workers = min(cpu_count(), len(bw_data_map))
    
    # 准备参数
    process_args = [(ip_port, relay_data, mapping_path, output_dir) 
                   for ip_port, relay_data in bw_data_map.items()]
    
    print(f"使用 {max_workers} 个工作进程处理 {len(process_args)} 个中继的可视化")
    
    successful_count = 0
    with Pool(processes=max_workers) as pool:
        results = pool.map(process_single_relay, process_args)
        successful_count = sum(results)
    
    return successful_count

def main():
    # 加载恶意中继列表
    malicious_ips = load_malicious_relays(MALICIOUS_RELAYS_FILE)
    
    if not malicious_ips:
        print("未找到恶意中继")
        return
    
    # 查找带宽JSON文件
    bw_json_files = find_json_files(BW_JSON_DIR)
    if not bw_json_files:
        print(f"在 {BW_JSON_DIR} 中未找到带宽JSON文件")
        return
    
    print(f"找到 {len(bw_json_files)} 个带宽JSON文件")
    
    # 使用多进程并行加载恶意中继的带宽数据
    bw_data_map = load_bw_data_parallel(malicious_ips, bw_json_files)
    
    if not bw_data_map:
        print("未找到恶意中继的带宽数据")
        print("可能的原因:")
        print("1. IP端口格式不匹配")
        print("2. 恶意中继不在这些带宽文件中")
        print("3. 带宽文件中的数据结构不同")
        return
    
    # 使用多进程并行处理每个中继的可视化
    successful_count = process_relays_parallel(bw_data_map, MAPPING_FILE_PATH, OUTPUT_DIR)
    
    print(f"\n完成! 成功处理 {successful_count} 个恶意中继，共 {len(bw_data_map)} 个")

if __name__ == "__main__":
    main()