import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import os
import ujson
import matplotlib.pyplot as plt
from collections import Counter
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

# 配置matplotlib，确保英文显示正常
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12
plt.rcParams["font.family"] = ["Arial", "Helvetica", "sans-serif"]

# 全局变量（多进程共享feature目录路径）
FEATURE_DIR = ""

# org属性 -> VPS服务商名称映射（通过映射实现合并功能，未命中的归为Others）
ORG_TO_VPS = {
    "Akamai Technologies, Inc.": "Akamai",  # 缩短显示名称
    "Linode": "Linode",
    "Linode, LLC": "Linode",  # 合并到 Linode
    "Hetzner": "Hetzner",
    "Hetzner Online GmbH": "Hetzner",  # 合并到 Hetzner
    "Cloud Hel1": "Cloud Hel1"  # 新增的第五个服务商
}

# 按照最终会展示的 5 个大类名称进行颜色分配
# 这里我们定义最终展示的5个大类的固定顺序和颜色
FINAL_CATEGORIES = [
    "Akamai",
    "Linode",
    "Hetzner",
    "Cloud Hel1"
]

# 自定义颜色列表（前4个对应FINAL_CATEGORIES，最后1个固定为Others）
CUSTOM_COLORS = [
    "#4D6486",   # （深青灰） -> Akamai
    "#CAD8D9",   # （中蓝） -> Linode
    "#F1F1E4",   # （浅天蓝，原Limestone颜色） -> Hetzner
    "#547CAE",   # （浅青灰） -> Cloud Hel1
    "#b6c2c3"    # Others（浅米色）
]

# 建立最终大类名称与颜色的固定映射
VPS_TO_COLOR = {
    vps_name: CUSTOM_COLORS[i] 
    for i, vps_name in enumerate(FINAL_CATEGORIES)
}


def process_feature_file(filename):
    """处理单个feature JSON文件，提取label=1的中继的(ip, port)"""
    if not filename.endswith('.json'):
        return set()
    
    file_path = os.path.join(FEATURE_DIR, filename)
    malicious_ips = set()
    
    try:
        with open(file_path, 'rb') as f:
            content = ujson.load(f)
        
        for relay in content:
            ip_port = relay.get('ip_port', '').strip()
            if not ip_port or ':' not in ip_port:
                continue
            ip, port = ip_port.split(':', 1)
            ip = ip.strip()
            port = port.strip()
            if not ip or not port:
                continue
            
            if relay.get('label') == 1:
                malicious_ips.add((ip, port))
    
    except Exception as e:
        print(f"Error processing file {filename}: {e}")
    
    return malicious_ips

def get_malicious_relays(feature_dir):
    """多进程提取所有label=1的恶意中继的(ip, port)"""
    global FEATURE_DIR
    FEATURE_DIR = feature_dir
    
    all_files = [f for f in os.listdir(feature_dir) if f.endswith('.json')]
    total_files = len(all_files)
    if total_files == 0:
        print("No JSON files found in feature directory")
        return set()
    
    num_workers = min(cpu_count(), total_files)
    print(f"Processing {total_files} feature files with {num_workers} processes...")
    
    malicious_relays = set()
    with Pool(num_workers) as pool:
        for file_result in tqdm(
            pool.imap_unordered(process_feature_file, all_files),
            total=total_files, desc="Extracting malicious relays"
        ):
            malicious_relays.update(file_result)
    
    print(f"Extracted {len(malicious_relays)} malicious relays with label=1")
    return malicious_relays

def analyze_vps_provider_distribution(feature_dir, relay_info_path, output_dir='vps_provider_results'):
    """统计恶意中继的VPS服务商分布（统计所有的服务商，不局限于预设的几个）"""
    # 1. 获取恶意中继的(ip, port)
    malicious_relays = get_malicious_relays(feature_dir)
    if not malicious_relays:
        print("No malicious relays found, cannot analyze VPS provider distribution")
        return
    
    # 2. 读取relay_info并匹配恶意中继的org属性
    try:
        with open(relay_info_path, 'rb') as f:
            relay_info_data = ujson.load(f)
        if not isinstance(relay_info_data, list):
            relay_info_data = [relay_info_data]
        print(f"Successfully loaded relay info data, total {len(relay_info_data)} entries")
    except Exception as e:
        print(f"Failed to load relay info file: {e}")
        return
    
    # 3. 提取恶意中继的真实 org 属性并根据前五归类
    vps_providers = []
    for relay in relay_info_data:
        ip = relay.get('ip', '').strip()
        port = relay.get('port', '').strip()
        if not ip or not port:
            continue
        relay_key = (ip, port)
        
        if relay_key in malicious_relays:
            org = relay.get('org', '').strip()
            
            # 如果 org 为空，标记为 Unknown，在映射中会被归为 Others
            if not org:
                org = "Unknown"
            
            vps = ORG_TO_VPS.get(org, "Others")
            vps_providers.append(vps)
    
    if not vps_providers:
        print("No VPS provider data matched for malicious relays")
        return
    
    print(f"Matched VPS provider data for {len(vps_providers)} malicious relays, starting analysis...")
    
    # 4. 统计VPS服务商分布
    vps_counter = Counter(vps_providers)
    total = len(vps_providers)
    # 按数量从大到小排序
    sorted_providers = sorted(vps_counter.items(), key=lambda x: x[1], reverse=True) 
    
    print("\nVPS provider distribution statistics (Malicious Relays):")
    print("-" * 50)
    for provider, count in sorted_providers:
        print(f"  {provider}: {count} entries ({count/total*100:.2f}%)")
    print("-" * 50)

    # === 恢复绘图部分 ===
    labels = [item[0] for item in sorted_providers]
    sizes = [item[1] for item in sorted_providers]
    
    # 5. 分配颜色（核心修改：用固定映射确保无重复）
    color_list = []
    for label in labels:
        if label == "Others":
            color_list.append(CUSTOM_COLORS[-1])  # Others初始使用最后一个颜色
        else:
            # 从固定映射中取颜色，确保每个服务商唯一
            color_list.append(VPS_TO_COLOR[label])
            
    # 突出显示占比最大的服务商，并将它和 Others 的颜色对换
    max_idx = sizes.index(max(sizes))
    explode = [0.1 if i == max_idx else 0 for i in range(len(sizes))]
    
    # 查找 Others 的索引
    try:
        others_idx = labels.index("Others")
        # 交换最大块和 Others 的颜色
        temp_color = color_list[max_idx]
        color_list[max_idx] = color_list[others_idx]
        color_list[others_idx] = temp_color
    except ValueError:
        # 如果没有 Others，就不对换颜色了
        pass
    
    # 6. 绘制饼状图
    plt.figure(figsize=(10, 7))
    
    wedges, texts, autotexts = plt.pie(
        sizes,
        explode=explode,
        labels=labels,
        colors=color_list,  # 使用无重复的颜色列表
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.85,
        textprops=dict(color="black"),
        wedgeprops={'edgecolor': 'black', 'linewidth': 1}
    )
    
    # 美化文本
    for i, text in enumerate(texts):
        text.set_fontsize(18)
        # 单独把 Cloud Hel1 往左边移动一点点
        if text.get_text() == "Cloud Hel1":
            pos = text.get_position()
            # pos 是一个 (x, y) 元组，把 x 减小一点即可左移
            text.set_position((pos[0] - 0.15, pos[1]))
            
    for autotext in autotexts:
        autotext.set_fontsize(12)
        autotext.set_color("darkblue")
    
    # 标题
    # plt.title("Distribution of VPS Providers in Malicious Relays (label=1)", fontsize=15, pad=20)
    plt.axis('equal')
    
    # 保存图片
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'malicious_vps_provider_distribution.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 输出统计结果
    print(f"\nPie chart saved to: {output_path}")

if __name__ == "__main__":
    # 数据路径
    feature_directory = os.path.join(BASE_DIR, "adversarial_learning/feature_2024_2025")
    relay_info_file = os.path.join(BASE_DIR, "feature_attract/set_feature/descriptor_data/2024_2025.json")
    
    # 执行分析
    analyze_vps_provider_distribution(feature_directory, relay_info_file)
    print("Analysis completed!")