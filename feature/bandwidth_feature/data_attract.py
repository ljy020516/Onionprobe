import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import json
from tqdm import tqdm
from joblib import Parallel, delayed
import multiprocessing

def process_features(original_features):
    """处理单条中继的特征维度（720×42 → 720×18）"""
    processed = []
    for row in original_features:
        processed_row = []
        # 42个特征分为6组，每组7个
        for i in range(6):
            group = row[i*7 : (i+1)*7]
            if len(group) != 7:
                continue  # 跳过异常数据
            # 保留第2个特征（索引1）
            processed_row.append(group[1])
            # 取4-6个特征（索引3-5）的最小值
            processed_row.append(min(group[3], group[4], group[5]))
            # 保留第7个特征（索引6）
            processed_row.append(group[6])
        if len(processed_row) == 18:
            processed.append(processed_row)
    return processed

def process_single_file(file_path):
    """处理单个JSON文件，返回处理后的中继列表"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        processed = []
        for relay in data:
            # 只保留ip_port和处理后的features
            processed_relay = {
                "ip_port": relay.get("ip_port", ""),
                "features": process_features(relay.get("features", []))
            }
            processed.append(processed_relay)
        return processed
    
    except Exception as e:
        print(f"处理文件 {os.path.basename(file_path)} 时出错: {str(e)}")
        return []

def main():
    # 配置路径
    input_dir = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/all_feature_2026_02")
    output_dir = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/all_2026_02")
    batch_size = 1000  # 每1000个中继存一个文件
    max_workers = multiprocessing.cpu_count()  # 使用所有可用CPU核心
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成所有输入文件路径（0到127）
    input_files = [
        os.path.join(input_dir, f"relays_features_batch_{i}.json")
        for i in range(128)
    ]
    # 过滤不存在的文件
    valid_files = [f for f in input_files if os.path.exists(f)]
    print(f"发现 {len(valid_files)} 个有效文件（共128个）")
    
    # 多核并行处理所有文件
    print(f"使用 {max_workers} 个CPU核心并行处理...")
    results = Parallel(
        n_jobs=max_workers,
        verbose=10,  # 显示并行处理进度
        batch_size=1  # 每个核心处理1个文件
    )(delayed(process_single_file)(file) for file in valid_files)
    
    # 合并所有处理结果
    all_relays = []
    for res in results:
        all_relays.extend(res)
    print(f"共处理 {len(all_relays)} 个中继")
    
    # 按批次保存结果
    output_counter = 0
    for i in range(0, len(all_relays), batch_size):
        batch = all_relays[i:i+batch_size]
        output_file = os.path.join(output_dir, f"processed_relays_{output_counter}.json")
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(batch, f, ensure_ascii=False, indent=2)
            output_counter += 1
        except Exception as e:
            print(f"保存文件 {output_file} 时出错: {str(e)}")
    
    print(f"处理完成！生成 {output_counter} 个输出文件")

if __name__ == "__main__":
    main()
    