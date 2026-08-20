import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import glob
import re
import multiprocessing as mp
from functools import partial
from tqdm import tqdm

# 适配Linux系统进程启动方式（Windows系统可改为'spawn'，无需force=True）
mp.set_start_method('fork', force=True)

def normalize_to_underscore(ip_port):
    """
    将特征文件中的IP:PORT格式转换为IP_PORT格式（匹配恶意中继列表的格式）
    示例：1.1.162.88:9001 → 1.1.162.88_9001
    """
    if isinstance(ip_port, str) and ':' in ip_port:
        return ip_port.replace(':', '_')
    return ip_port  # 若格式异常，直接返回原字符串（后续会被判定为正常中继）

def load_malicious_relays(malicious_file_path):
    """
    加载恶意中继列表文件，提取IP_端口格式的恶意中继，返回set集合（便于O(1)查询）
    忽略注释行（#开头）和空行，验证格式合法性
    """
    malicious_set = set()
    
    try:
        # 读取恶意列表文件（支持utf-8编码，忽略无法解码的字符）
        with open(malicious_file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line_stripped = line.strip()
                
                # 1. 跳过注释行和空行
                if not line_stripped or line_stripped.startswith('#'):
                    continue
                
                # 2. 分割字段（按制表符分割，取第一个字段：IP_端口）
                parts = line_stripped.split('\t')
                if len(parts) < 1:
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（无有效字段），跳过 → 原行：{line_stripped}")
                    continue
                
                malicious_ip_port = parts[0].strip()
                
                # 3. 验证IP_端口格式（必须包含下划线，且分割后为IP和端口两部分）
                if '_' not in malicious_ip_port:
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（无下划线），跳过 → IP_端口：{malicious_ip_port}")
                    continue
                ip_part, port_part = malicious_ip_port.split('_', 1)
                if not ip_part or not port_part.isdigit():
                    print(f"⚠️  警告：恶意列表第{line_num}行格式错误（IP或端口无效），跳过 → IP_端口：{malicious_ip_port}")
                    continue
                
                # 4. 加入恶意集合
                malicious_set.add(malicious_ip_port)
        
        print(f"✅ 成功加载恶意中继列表：共 {len(malicious_set)} 个恶意中继")
        return malicious_set
    
    except FileNotFoundError:
        print(f"❌ 错误：恶意中继列表文件不存在 → 路径：{malicious_file_path}")
        raise  # 终止程序，避免后续无效处理
    except PermissionError:
        print(f"❌ 错误：无权限读取恶意中继列表 → 路径：{malicious_file_path}")
        raise
    except Exception as e:
        print(f"❌ 错误：加载恶意中继列表失败 → 原因：{str(e)}")
        raise

def process_single_feature_file(file_path, malicious_set):
    """
    处理单个特征文件：为每个中继添加label属性（1=恶意，0=正常）
    返回处理结果（成功/失败）和详细信息
    """
    try:
        # 1. 读取特征文件
        file_name = os.path.basename(file_path)
        with open(file_path, 'r', encoding='utf-8') as f:
            relay_features = json.load(f)
        
        if not isinstance(relay_features, list):
            return (False, f"文件 {file_name} 格式错误（非JSON数组），跳过")
        if len(relay_features) == 0:
            return (True, f"文件 {file_name} 为空（无中继数据），跳过")
        
        # 2. 为每个中继添加label
        malicious_count = 0  # 当前文件中恶意中继数量
        normal_count = 0     # 当前文件中正常中继数量
        invalid_count = 0    # 当前文件中无效条目数量（缺少ip_port）
        
        for relay in relay_features:
            # 检查是否包含ip_port字段
            if 'ip_port' not in relay or not isinstance(relay['ip_port'], str):
                invalid_count += 1
                continue
            
            # 转换IP格式并判断是否为恶意中继
            normalized_ip = normalize_to_underscore(relay['ip_port'])
            if normalized_ip in malicious_set:
                relay['label'] = 1
                malicious_count += 1
            else:
                relay['label'] = 0
                normal_count += 1
        
        # 3. 保存修改后的文件（覆盖原文件，如需保留原文件可修改路径）
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(relay_features, f, ensure_ascii=False, indent=2)
        
        # 4. 生成处理结果信息
        total_valid = malicious_count + normal_count
        result_msg = (
            f"文件 {file_name} 处理完成 → "
            f"有效中继：{total_valid} 个（恶意：{malicious_count} 个，正常：{normal_count} 个），"
            f"无效条目：{invalid_count} 个（缺少ip_port）"
        )
        return (True, result_msg)
    
    except json.JSONDecodeError:
        return (False, f"文件 {os.path.basename(file_path)} 解析失败（非合法JSON），跳过")
    except PermissionError:
        return (False, f"文件 {os.path.basename(file_path)} 无写入权限，跳过")
    except Exception as e:
        return (False, f"文件 {os.path.basename(file_path)} 处理失败 → 原因：{str(e)}")

def batch_process_feature_files(feature_dir, malicious_set, num_workers=None):
    """
    批量处理所有特征文件（多核并行）：
    1. 查找所有 merged_features_*.json 格式的特征文件
    2. 按文件编号排序（确保处理顺序一致）
    3. 用进程池并行处理，显示进度
    4. 统计全局处理结果
    """
    # 1. 查找特征文件并按编号排序
    feature_file_pattern = os.path.join(feature_dir, 'merged_features_*.json')
    feature_files = glob.glob(feature_file_pattern)
    
    if not feature_files:
        print(f"❌ 错误：在特征目录中未找到符合条件的文件 → 目录：{feature_dir}，格式：merged_features_*.json")
        return
    
    # 按文件编号排序（如 merged_features_0.json → merged_features_125.json）
    def extract_file_number(file_path):
        match = re.search(r'merged_features_(\d+)\.json', file_path)
        return int(match.group(1)) if match else -1  # 无编号的文件排最后
    
    feature_files_sorted = sorted(feature_files, key=extract_file_number)
    total_files = len(feature_files_sorted)
    print(f"\n✅ 找到特征文件：共 {total_files} 个（已按编号排序）")

    # 2. 确定进程数（默认使用CPU核心数的80%，避免系统资源过载）
    if num_workers is None:
        cpu_count = mp.cpu_count()
        num_workers = min(max(1, int(cpu_count * 0.8)), total_files)  # 最多不超过文件数
    num_workers = max(1, min(num_workers, total_files))  # 确保进程数合法
    print(f"🔧 并行配置：使用 {num_workers} 个进程处理 {total_files} 个文件")

    # 3. 用进程池并行处理文件
    # 创建偏函数：固定malicious_set参数，只传入file_path
    process_func = partial(process_single_feature_file, malicious_set=malicious_set)
    
    print("\n🚀 开始批量处理特征文件...")
    with mp.Pool(processes=num_workers) as pool:
        # 用tqdm显示全局进度
        results = list(tqdm(
            pool.imap(process_func, feature_files_sorted),
            total=total_files,
            desc="全局处理进度",
            unit="文件",
            ncols=100
        ))

    # 4. 统计全局结果
    total_success = 0    # 成功处理的文件数
    total_failed = 0     # 失败处理的文件数
    global_malicious = 0 # 所有文件中恶意中继总数
    global_normal = 0    # 所有文件中正常中继总数
    global_invalid = 0   # 所有文件中无效条目总数
    failed_messages = [] # 失败文件的详细信息

    for success, msg in results:
        if success:
            total_success += 1
            # 从成功消息中提取恶意/正常/无效数量
            count_match = re.search(
                r'恶意：(\d+) 个，正常：(\d+) 个.*无效条目：(\d+) 个',
                msg
            )
            if count_match:
                global_malicious += int(count_match.group(1))
                global_normal += int(count_match.group(2))
                global_invalid += int(count_match.group(3))
        else:
            total_failed += 1
            failed_messages.append(msg)

    # 5. 输出全局统计报告
    print(f"\n=== 批量处理完成 ====")
    print(f"文件处理结果：成功 {total_success} 个 / 失败 {total_failed} 个（总计 {total_files} 个）")
    print(f"中继标签统计：恶意 {global_malicious} 个 / 正常 {global_normal} 个（有效中继 {global_malicious + global_normal} 个）")
    print(f"无效条目统计：共 {global_invalid} 个（缺少ip_port字段）")
    
    # 输出失败文件详情（最多显示10个，避免日志过长）
    if failed_messages:
        print(f"\n⚠️  失败文件详情（共 {len(failed_messages)} 个，显示前10个）：")
        for i, msg in enumerate(failed_messages[:10], 1):
            print(f"  {i}. {msg}")
        if len(failed_messages) > 10:
            print(f"  ... 还有 {len(failed_messages) - 10} 个失败文件未显示")

def main():
    """
    主函数：配置路径 → 加载恶意列表 → 批量处理特征文件
    """
    # -------------------------- 路径配置 --------------------------
    # 恶意中继列表路径（请确认与实际文件一致）
    MALICIOUS_FILE_PATH = os.path.join(BASE_DIR, "feature_attract/mal_fps_2024_2025.txt")
    # 合并后的特征文件目录（请确认与实际目录一致）
    FEATURE_DIR = os.path.join(BASE_DIR, "adversarial_learning/feature_2024_2025")
    # 手动指定进程数（None则自动计算，建议保持None）
    MANUAL_WORKERS = None
    # ---------------------------------------------------------------

    print("=" * 60)
    print("          中继特征文件 label 标签添加工具          ")
    print("=" * 60)

    # 步骤1：加载恶意中继列表
    print("\n【步骤1/2】加载恶意中继列表...")
    try:
        malicious_relays = load_malicious_relays(MALICIOUS_FILE_PATH)
    except Exception:
        print("\n❌ 加载恶意列表失败，程序终止")
        return

    # 步骤2：批量处理特征文件，添加label
    print("\n【步骤2/2】批量处理特征文件...")
    batch_process_feature_files(FEATURE_DIR, malicious_relays, MANUAL_WORKERS)

    print(f"\n" + "=" * 60)
    print(f"任务完成！所有特征文件已更新，新增 label 属性：")
    print(f"  - label=1：恶意中继（来自 {os.path.basename(MALICIOUS_FILE_PATH)}）")
    print(f"  - label=0：正常中继（不在恶意列表中）")
    print(f"  - 结果路径：{FEATURE_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()