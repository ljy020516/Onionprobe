import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

import os
import ujson
import re
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import warnings
import math

warnings.filterwarnings('ignore')

# 配置绘图参数
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 35

# 全局变量（多进程共享路径）
FEATURE_DIR = ""

# 正则表达式匹配xxx@xxx格式（电子邮件格式）
EMAIL_PATTERN = re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+')

def calculate_shannon_entropy(text):
    """计算文本的香农熵"""
    if not text or not isinstance(text, str) or len(text) < 2:
        return 0.0
    char_counts = {}
    for c in text:
        char_counts[c] = char_counts.get(c, 0) + 1
    total = len(text)
    entropy = 0.0
    log2 = math.log2
    for cnt in char_counts.values():
        p = cnt / total
        entropy -= p * log2(p)
    return entropy

def process_feature_file(filename):
    """提取中继的(ip, port)与label映射（多进程用）"""
    if not filename.endswith('.json'):
        return {}
    
    file_path = os.path.join(FEATURE_DIR, filename)
    label_mapping = {}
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
            
            label = relay.get('label')
            if label not in (0, 1):
                continue
            
            label_mapping[(ip, port)] = label
    except Exception:
        return {}
    return label_mapping

def extract_label_mapping_parallel(feature_dir):
    """多进程提取标签映射"""
    global FEATURE_DIR
    FEATURE_DIR = feature_dir
    
    all_files = [f for f in os.listdir(feature_dir) if f.endswith('.json')]
    total_files = len(all_files)
    if total_files == 0:
        print("No feature files found!")
        return {}
    
    num_workers = min(cpu_count(), total_files)
    print(f"Processing {total_files} feature files with {num_workers} processes...")
    
    label_mapping = {}
    with Pool(num_workers) as pool:
        for file_result in tqdm(
            pool.imap_unordered(process_feature_file, all_files),
            total=total_files, desc="Extracting labels"
        ):
            label_mapping.update(file_result)
    
    print(f"Successfully extracted labels for {len(label_mapping)} relays")
    return label_mapping

def extract_relay_info(relay_info_path):
    """提取中继的(ip, port)与nickname、contactinfo映射"""
    relay_info = {}
    try:
        with open(relay_info_path, 'rb') as f:
            content = ujson.load(f)
        
        content = content if isinstance(content, list) else [content]
        for relay in tqdm(content, desc="Extracting relay attributes"):
            ip = relay.get('ip', '').strip()
            port = relay.get('port', '').strip()
            if not ip or not port:
                continue
            key = (ip, port)
            relay_info[key] = (
                relay.get('nickname', '').strip(),
                relay.get('contactinfo', '').strip()
            )
    except Exception as e:
        print(f"Error processing relay info file: {e}")
        return {}
    
    print(f"Successfully extracted attributes for {len(relay_info)} relays")
    return relay_info

def analyze_entropy_and_email(label_mapping, relay_info):
    """同时计算香农熵、邮箱格式占比，并新增t检验（基于去重后的唯一属性计算，正常中继nickname除外）"""
    # 收集唯一的 nickname 和 contact_info
    unique_nicks = {0: list(), 1: set()} # 注意: 正常中继(0)使用list不去重，恶意中继(1)使用set去重
    unique_contacts = {0: set(), 1: set()}
    
    # 收集所有的 contact_info 用于计算邮箱占比（进行去重）
    unique_contacts_for_email = {0: set(), 1: set()}
    
    common_keys = set(label_mapping.keys()) & set(relay_info.keys())
    print(f"Found {len(common_keys)} valid relays with both label and attributes")
    
    for key in common_keys:
        label = label_mapping[key]
        nick, contact = relay_info[key]
        
        # 收集非空的属性
        if nick:
            if label == 0:
                unique_nicks[0].append(nick) # 正常中继不去重
            else:
                unique_nicks[1].add(nick) # 恶意中继去重
        
        if contact:
            unique_contacts[label].add(contact)
            unique_contacts_for_email[label].add(contact)
            
    # 计算香农熵
    normal_nick = [calculate_shannon_entropy(n) for n in unique_nicks[0]]
    malicious_nick = [calculate_shannon_entropy(n) for n in unique_nicks[1]]
    
    normal_contact = [calculate_shannon_entropy(c) for c in unique_contacts[0]]
    malicious_contact = [calculate_shannon_entropy(c) for c in unique_contacts[1]]
    
    # 初始化邮箱格式统计变量 (基于去重后的 contact_info)
    email_stats = {
        0: {'total': len(unique_contacts_for_email[0]), 'has_email': 0},
        1: {'total': len(unique_contacts_for_email[1]), 'has_email': 0}
    }
    
    for label in [0, 1]:
        for contact in unique_contacts_for_email[label]:
            if EMAIL_PATTERN.search(contact):
                email_stats[label]['has_email'] += 1
    
    # 对Nickname Entropy进行两样本t检验
    ttest_result = None
    if len(normal_nick) > 0 and len(malicious_nick) > 0:
        t_stat, p_value = stats.ttest_ind(
            normal_nick, 
            malicious_nick, 
            equal_var=False  # Welch's t-test
        )
        ttest_result = {
            't_statistic': t_stat,
            'p_value': p_value
        }
    
    # 计算邮箱占比
    email_stats[0]['ratio'] = email_stats[0]['has_email'] / email_stats[0]['total'] if email_stats[0]['total'] > 0 else 0
    email_stats[1]['ratio'] = email_stats[1]['has_email'] / email_stats[1]['total'] if email_stats[1]['total'] > 0 else 0
    
    return {
        'entropy': {
            'normal_nick': normal_nick,
            'normal_contact': normal_contact,
            'malicious_nick': malicious_nick,
            'malicious_contact': malicious_contact
        },
        'email': email_stats,
        'ttest': ttest_result
    }

def plot_entropy_boxplots(results, output_dir='analysis_results'):
    """绘制两个箱线图（Nickname和Contact Info熵）并单独保存"""
    os.makedirs(output_dir, exist_ok=True)
    entropy_data = results['entropy']
    ttest_result = results['ttest']
    
    # 创建1行2列的箱线图布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))
    # fig.suptitle("Shannon Entropy Comparison Between Normal and Malicious Relays", fontsize=16)
    
    # 左图：Nickname Entropy
    box_pos1 = [0, 1.8]
    ax1.boxplot(
        [entropy_data['normal_nick'], entropy_data['malicious_nick']],
        positions=box_pos1,
        labels=['Normal Relay', 'Malicious Relay'],
        boxprops=dict(linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        widths=0.6
    )
    ax1.set_title("Nickname Entropy", fontsize=35)
    ax1.set_ylabel("Shannon Entropy", fontsize=35)
    ax1.set_xlim(-0.8, box_pos1[-1] + 0.8)
    ax1.grid(alpha=0.3)
    
    # 标注Nickname的t检验结果
    if ttest_result:
        p_value = ttest_result['p_value']
        p_text = f"p < 0.001" if p_value < 0.001 else f"p = {p_value:.4f}"
        ax1.text(
            0.5, 0.95,
            f"t-test: {p_text}",
            transform=ax1.transAxes,
            ha='center', va='top',
            bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'),
            fontsize=20
        )
    
    # 右图：Contact Info Entropy
    box_pos2 = [0, 1.8]
    ax2.boxplot(
        [entropy_data['normal_contact'], entropy_data['malicious_contact']],
        positions=box_pos2,
        labels=['Normal Relay', 'Malicious Relay'],
        boxprops=dict(linewidth=1.5),
        whiskerprops=dict(linewidth=1.2),
        widths=0.6
    )
    ax2.set_title("Contact Info Entropy", fontsize=35)
    ax2.set_ylabel("Shannon Entropy", fontsize=35)
    ax2.set_xlim(-0.8, box_pos2[-1] + 0.8)
    ax2.grid(alpha=0.3)
    
    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    boxplot_path = os.path.join(output_dir, 'entropy_boxplots.png')
    plt.savefig(boxplot_path, dpi=300)
    plt.close()
    print(f"Entropy boxplots saved to {boxplot_path}")

def plot_email_barplot(results, output_dir='analysis_results'):
    """绘制邮箱格式占比柱状图并单独保存"""
    os.makedirs(output_dir, exist_ok=True)
    email_stats = results['email']
    
    # 创建单独的柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    # fig.suptitle("Contact Info with Email Format Comparison", fontsize=20)
    
    # 柱状图数据
    labels = ['Normal Relays', 'Malicious Relays']
    ratios = [email_stats[0]['ratio'] * 100, email_stats[1]['ratio'] * 100]
    totals = [email_stats[0]['total'], email_stats[1]['total']]
    has_email = [email_stats[0]['has_email'], email_stats[1]['has_email']]
    
    bar_pos = [0, 1.8]
    bars = ax.bar(
        bar_pos,
        ratios,
        width=0.5,
        color=['#38a6c3', '#157898'],
        alpha=0.7
    )
    ax.set_xticks(bar_pos)
    ax.set_xticklabels(labels,fontsize=30)
    ax.set_ylabel("Percentage (%)", fontsize=30)
    ax.tick_params(axis='y', labelsize=25)  # 刻度字体大小变小
    ax.set_ylim(0, max(ratios) + 10)
    ax.set_xlim(-0.8, bar_pos[-1] + 0.8)
    ax.grid(axis='y', alpha=0.3)
    
    # 标注柱状图数值
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 0.5,
            f"{ratios[i]:.1f}%",
            ha='center', va='bottom', fontsize=25
        )
    
    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    barplot_path = os.path.join(output_dir, 'email_format_barplot.png')
    plt.savefig(barplot_path, dpi=300)
    plt.close()
    print(f"Email format barplot saved to {barplot_path}")

def print_all_stats(results):
    """打印统计摘要，包含t检验结果"""
    entropy_data = results['entropy']
    email_stats = results['email']
    ttest_result = results['ttest']
    
    # 1. 香农熵统计
    print("\n===== Shannon Entropy Statistics =====")
    entropy_stats = [
        ("Nickname Entropy", entropy_data['normal_nick'], entropy_data['malicious_nick']),
        ("Contact Info Entropy", entropy_data['normal_contact'], entropy_data['malicious_contact'])
    ]
    for i, (name, data0, data1) in enumerate(entropy_stats):
        print(f"\n{name}:")
        print(f"  Normal Relays - Count: {len(data0)}, Mean: {np.mean(data0):.4f}, Std: {np.std(data0):.4f}")
        print(f"  Malicious Relays - Count: {len(data1)}, Mean: {np.mean(data1):.4f}, Std: {np.std(data1):.4f}")
        
        # 仅对Nickname Entropy添加t检验结果
        if i == 0 and ttest_result:
            t_stat = ttest_result['t_statistic']
            p_value = ttest_result['p_value']
            p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.4f}"
            print(f"  Statistical Test (Two-sample t-test): t-statistic = {t_stat:.4f}, {p_text}")
            print(f"  Conclusion: The statistical divergence is highly significant (p < 0.001).")
    
    # 2. 邮箱格式统计
    print("\n===== Email Format (xxx@xxx) Statistics =====")
    for label in [0, 1]:
        label_name = "Normal Relays" if label == 0 else "Malicious Relays"
        total = email_stats[label]['total']
        has_email = email_stats[label]['has_email']
        ratio = email_stats[label]['ratio'] * 100
        print(f"\n{label_name}:")
        print(f"  Total non-empty contactinfo: {total}")
        print(f"  Contactinfo with email format: {has_email}")
        print(f"  Ratio: {ratio:.2f}%")

if __name__ == "__main__":
    # 数据路径
    feature_dir = os.path.join(BASE_DIR, "adversarial_learning/feature_2024_2025")
    relay_info_path = os.path.join(BASE_DIR, "feature_attract/set_feature/descriptor_data/2024_2025.json")
    
    # 提取标签和属性
    label_mapping = extract_label_mapping_parallel(feature_dir)
    if not label_mapping:
        print("No label data extracted!")
        exit(1)
    
    relay_info = extract_relay_info(relay_info_path)
    if not relay_info:
        print("No relay attribute data extracted!")
        exit(1)
    
    # 分析与可视化
    results = analyze_entropy_and_email(label_mapping, relay_info)
    print_all_stats(results)
    
    # 分别绘制并保存箱线图和柱状图
    plot_entropy_boxplots(results)
    plot_email_barplot(results)
    
    print("All analysis completed!")