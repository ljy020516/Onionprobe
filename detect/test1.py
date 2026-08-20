import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import numpy as np
import torch
import joblib  # 用于加载LightGBM模型和预处理组件
from tqdm import tqdm
from datetime import datetime

# --------------------------
# 1. 必要组件定义（保留特征处理器，移除原Discriminator）
# --------------------------
class PositionWiseFeatureProcessor:
    def __init__(self):
        self.norm_params = {
            'set_feature': None,
            'time_feature': None,
            'bandwidth_feature': None
        }
        self.bandwidth_subgroups = [
            (0, 1, 2), (3, 4, 5), (6, 7, 8),
            (9, 10, 11), (12, 13, 14), (15, 16, 17)
        ]

    def fit(self, features, feature_type):
        if feature_type == 'set_feature':
            n_samples, n_dims = features.shape
            self.norm_params[feature_type] = []
            for i in range(n_dims):
                data = features[:, i]
                p1 = np.percentile(data, 1)
                p99 = np.percentile(data, 99)
                filtered_data = data[(data >= p1) & (data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))
        
        elif feature_type == 'time_feature':
            n_samples, n_rows, n_cols = features.shape
            flattened = features.reshape(n_samples, -1)
            self.norm_params[feature_type] = []
            for i in range(flattened.shape[1]):
                data = flattened[:, i]
                valid_mask = (data != -2.0)
                valid_data = data[valid_mask]
                if len(valid_data) == 0:
                    self.norm_params[feature_type].append((-1.0, 1.0))
                    continue
                p1 = np.percentile(valid_data, 1)
                p99 = np.percentile(valid_data, 99)
                filtered_data = valid_data[(valid_data >= p1) & (valid_data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))
        
        elif feature_type == 'bandwidth_feature':
            n_samples, n_time_steps, n_dims = features.shape
            flattened = features.reshape(-1, n_dims)
            group_mask = np.ones((flattened.shape[0], 6), dtype=bool)
            for subgroup_idx, (i, j, k) in enumerate(self.bandwidth_subgroups):
                subgroup_zero = (flattened[:, i] == 0) & (flattened[:, j] == 0) & (flattened[:, k] == 0)
                group_mask[:, subgroup_idx] = ~subgroup_zero
            self.norm_params[feature_type] = []
            for pos in range(n_dims):
                subgroup_idx = next(sg_idx for sg_idx, sg in enumerate(self.bandwidth_subgroups) if pos in sg)
                valid_mask = group_mask[:, subgroup_idx]
                valid_data = flattened[valid_mask, pos]
                if len(valid_data) == 0:
                    self.norm_params[feature_type].append((-1.0, 1.0))
                    continue
                p1 = np.percentile(valid_data, 1)
                p99 = np.percentile(valid_data, 99)
                filtered_data = valid_data[(valid_data >= p1) & (valid_data <= p99)]
                min_val = np.min(filtered_data)
                max_val = np.max(filtered_data)
                if min_val == max_val:
                    max_val = min_val + 1e-8
                self.norm_params[feature_type].append((min_val, max_val))

    def transform(self, features, feature_type):
        if feature_type == 'set_feature':
            n_samples, n_dims = features.shape
            transformed = np.zeros_like(features, dtype=np.float32)
            for i in range(n_dims):
                min_val, max_val = self.norm_params[feature_type][i]
                transformed[:, i] = -1 + 2 * (features[:, i] - min_val) / (max_val - min_val)
                transformed[:, i] = np.clip(transformed[:, i], -0.999999, 0.999999)
            return transformed
        elif feature_type == 'time_feature':
            n_samples, n_rows, n_cols = features.shape
            flattened = features.reshape(n_samples, -1)
            transformed_flat = np.zeros_like(flattened, dtype=np.float32)
            for i in range(flattened.shape[1]):
                min_val, max_val = self.norm_params[feature_type][i]
                data = flattened[:, i]
                transformed_flat[:, i] = np.where(data == -2.0, -1.0, data)
                mask = data != -2.0
                if np.any(mask):
                    normalized = -1 + 2 * (data[mask] - min_val) / (max_val - min_val)
                    normalized = np.clip(normalized, -0.999999, 0.999999)
                    transformed_flat[mask, i] = normalized
            return transformed_flat.reshape(n_samples, n_rows, n_cols)
        elif feature_type == 'bandwidth_feature':
            n_samples, n_time_steps, n_dims = features.shape
            transformed = np.zeros_like(features, dtype=np.float32)
            flattened = features.reshape(-1, n_dims)
            group_mask = np.ones((flattened.shape[0], 6), dtype=bool)
            for subgroup_idx, (i, j, k) in enumerate(self.bandwidth_subgroups):
                subgroup_zero = (flattened[:, i] == 0) & (flattened[:, j] == 0) & (flattened[:, k] == 0)
                group_mask[:, subgroup_idx] = ~subgroup_zero
            for pos in range(n_dims):
                subgroup_idx = next(sg_idx for sg_idx, sg in enumerate(self.bandwidth_subgroups) if pos in sg)
                valid_mask = group_mask[:, subgroup_idx].reshape(-1)
                data = flattened[:, pos]
                transformed_data = np.full_like(data, -1.0, dtype=np.float32)
                if np.any(valid_mask):
                    min_val, max_val = self.norm_params[feature_type][pos]
                    valid_data = data[valid_mask]
                    normalized = -1 + 2 * (valid_data - min_val) / (max_val - min_val)
                    normalized = np.clip(normalized, -0.999999, 0.999999)
                    transformed_data[valid_mask] = normalized
                transformed.reshape(-1, n_dims)[:, pos] = transformed_data
            return transformed

# --------------------------
# 2. 数据加载（保持原有逻辑不变）
# --------------------------
def load_feature_data(feature_dir, known_mal_relays=None):
    data_files = [f for f in os.listdir(feature_dir) if f.endswith('.json')]
    samples = []
    invalid_dim_count = 0
    mal_relay_invalid_dim = []  # 记录维度错误的已知恶意中继
    
    for f in tqdm(data_files, desc="Loading feature files"):
        try:
            with open(os.path.join(feature_dir, f), 'r', encoding='utf-8') as file:
                content = json.load(file)
            
            if isinstance(content, list):
                for item in content:
                    if not all(k in item for k in ['ip_port', 'set_feature', 'time_feature', 'bandwidth_feature']):
                        continue  # 跳过缺少关键字段的样本
                    
                    # 维度校验（必须匹配训练时的特征形状）
                    set_feat = np.array(item['set_feature'], dtype=np.float32)
                    time_feat = np.array(item['time_feature'], dtype=np.float32)
                    bandwidth_feat = np.array(item['bandwidth_feature'], dtype=np.float32)
                    set_dim = set_feat.shape
                    time_dim = time_feat.shape
                    bandwidth_dim = bandwidth_feat.shape
                    
                    # 检查是否为已知恶意中继（若传入列表）
                    is_mal_relay = known_mal_relays and (item['ip_port'] in known_mal_relays)
                    
                    if set_dim != (15,) or time_dim != (3, 6) or bandwidth_dim != (720, 18):
                        invalid_dim_count += 1
                        err_msg = f"File {f} | IP {item['ip_port']} | Dim mismatch: set={set_dim}, time={time_dim}, bandwidth={bandwidth_dim}"
                        print(f"⚠️  {err_msg}")
                        if is_mal_relay:
                            mal_relay_invalid_dim.append(item['ip_port'])
                            print(f"❌  Known malicious relay {item['ip_port']} has invalid dimension (skipped)")
                        continue
                    
                    # 维度正确，添加样本
                    samples.append({
                        'ip_port': item['ip_port'],
                        'set_feature': set_feat,
                        'time_feature': time_feat,
                        'bandwidth_feature': bandwidth_feat
                    })
            
            else:  # 单样本JSON
                if not all(k in content for k in ['ip_port', 'set_feature', 'time_feature', 'bandwidth_feature']):
                    continue
                
                set_feat = np.array(content['set_feature'], dtype=np.float32)
                time_feat = np.array(content['time_feature'], dtype=np.float32)
                bandwidth_feat = np.array(content['bandwidth_feature'], dtype=np.float32)
                set_dim = set_feat.shape
                time_dim = time_feat.shape
                bandwidth_dim = bandwidth_feat.shape
                
                is_mal_relay = known_mal_relays and (content['ip_port'] in known_mal_relays)
                
                if set_dim != (15,) or time_dim != (3, 6) or bandwidth_dim != (720, 18):
                    invalid_dim_count += 1
                    err_msg = f"File {f} | IP {content['ip_port']} | Dim mismatch: set={set_dim}, time={time_dim}, bandwidth={bandwidth_dim}"
                    print(f"⚠️  {err_msg}")
                    if is_mal_relay:
                        mal_relay_invalid_dim.append(content['ip_port'])
                        print(f"❌  Known malicious relay {content['ip_port']} has invalid dimension (skipped)")
                    continue
                
                samples.append({
                    'ip_port': content['ip_port'],
                    'set_feature': set_feat,
                    'time_feature': time_feat,
                    'bandwidth_feature': bandwidth_feat
                })
        
        except Exception as e:
            print(f"❌ Failed to load file {f}: {str(e)}")
    
    # 打印加载总结
    print(f"\n📊 Data Loading Summary:")
    print(f"Total valid samples: {len(samples)}")
    print(f"Filtered invalid dimension samples: {invalid_dim_count}")
    if known_mal_relays and mal_relay_invalid_dim:
        print(f"Filtered known malicious relays (invalid dim): {len(mal_relay_invalid_dim)} | List: {mal_relay_invalid_dim}")
    
    return samples, mal_relay_invalid_dim

# --------------------------
# 3. 主检测函数（修改为使用LightGBM模型）
# --------------------------
def detect_suspicious_relays(
    lgb_model_path,  # LightGBM模型路径
    scaler_path,     # 标准化器路径
    processor_path,  # 特征处理器路径
    feature_dir, 
    output_file, 
    threshold=0.4,  # 与训练时一致的阈值
    mal_relay_path=os.path.join(BASE_DIR, "malicious_node/2025/mal.txt")
):
    # 步骤1：初始化设备（LightGBM主要使用CPU，保留设备信息用于兼容性）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")
    if device.type == "cuda":
        print(f"🔧 GPU name: {torch.cuda.get_device_name(0)}")

    # 步骤2：加载特征处理器
    print(f"\n🔧 Loading feature processor from: {processor_path}")
    try:
        processor = joblib.load(processor_path)
        print(f"✅ Successfully loaded feature processor")
    except Exception as e:
        print(f"❌ Failed to load feature processor: {str(e)}")
        return

    # 步骤3：加载标准化器
    print(f"\n🔧 Loading StandardScaler from: {scaler_path}")
    try:
        scaler = joblib.load(scaler_path)
        print(f"✅ Successfully loaded StandardScaler")
    except Exception as e:
        print(f"❌ Failed to load StandardScaler: {str(e)}")
        return

    # 步骤4：加载LightGBM模型
    print(f"\n🔧 Loading LightGBM model from: {lgb_model_path}")
    try:
        model = joblib.load(lgb_model_path)
        print(f"✅ Successfully loaded LightGBM model")
    except Exception as e:
        print(f"❌ Failed to load LightGBM model: {str(e)}")
        return

    # 步骤5：加载已知恶意中继
    print(f"\n📥 Loading known malicious relays from {mal_relay_path}")
    if not os.path.exists(mal_relay_path):
        print(f"⚠️  Known malicious relay file not found: {mal_relay_path}")
        known_mal_relays = []
        mal_relay_invalid_dim = []
    else:
        with open(mal_relay_path, 'r', encoding='utf-8') as f:
            known_mal_relays = [line.strip() for line in f if line.strip()]
        print(f"✅ Loaded {len(known_mal_relays)} known malicious relays")

    # 步骤6：加载检测数据
    print(f"\n📥 Loading detection data from {feature_dir}")
    samples, mal_relay_invalid_dim = load_feature_data(feature_dir, known_mal_relays)
    if len(samples) == 0:
        print("❌ No valid samples to detect!")
        return

    # 步骤7：特征预处理（适配LightGBM模型）
    def prepare_features(sample_batch):
        """将样本批处理为LightGBM输入格式（展平+归一化+标准化）"""
        # 提取批量特征
        set_feat_np = np.array([s['set_feature'] for s in sample_batch])
        time_feat_np = np.array([s['time_feature'] for s in sample_batch])
        bandwidth_feat_np = np.array([s['bandwidth_feature'] for s in sample_batch])
        
        # 归一化（与训练一致）
        set_feat_norm = processor.transform(set_feat_np, 'set_feature')
        time_feat_norm = processor.transform(time_feat_np, 'time_feature')
        bandwidth_feat_norm = processor.transform(bandwidth_feat_np, 'bandwidth_feature')
        
        # 展平所有特征并拼接（适配传统ML模型）
        batch_size = len(sample_batch)
        set_flat = set_feat_norm.reshape(batch_size, -1)
        time_flat = time_feat_norm.reshape(batch_size, -1)
        bandwidth_flat = bandwidth_feat_norm.reshape(batch_size, -1)
        
        # 拼接所有特征
        combined_features = np.hstack([set_flat, time_flat, bandwidth_flat])
        
        # 标准化（使用训练好的scaler）
        combined_features_scaled = scaler.transform(combined_features)
        
        return combined_features_scaled

    # 步骤8：批量预测
    print(f"\n🚀 Starting detection (threshold={threshold})...")
    suspicious_relays = {}  # 字典存储IP:概率，自动去重（保留最大概率）
    mal_prob_records = []  # 存储(恶意中继IP, 预测概率, 是否检测到)
    batch_size = 32
    total_batches = (len(samples) + batch_size - 1) // batch_size

    for i in tqdm(range(0, len(samples), batch_size), desc="Detecting batches", total=total_batches):
        batch = samples[i:i+batch_size]
        batch_ips = [s['ip_port'] for s in batch]
        
        # 预处理特征
        batch_features = prepare_features(batch)
        
        # 模型预测（获取恶意概率，1类的概率）
        probs = model.predict_proba(batch_features)[:, 1]  # LightGBM返回的是各类概率
        
        # 结果处理
        for ip_port, prob in zip(batch_ips, probs):
            prob_rounded = round(prob, 4)  # 保留4位小数
            # 记录可疑中继（概率>阈值），如果IP已存在则保留最大概率
            if prob > threshold:
                if ip_port in suspicious_relays:
                    if prob_rounded > suspicious_relays[ip_port]:
                        suspicious_relays[ip_port] = prob_rounded
                else:
                    suspicious_relays[ip_port] = prob_rounded
                
            # 记录已知恶意中继的预测结果
            if ip_port in known_mal_relays:
                is_detected = prob > threshold
                mal_prob_records.append({
                    'ip_port': ip_port,
                    'probability': prob_rounded,
                    'is_detected': is_detected
                })

    # 步骤9：统计已知恶意中继检测结果
    print(f"\n=================================================================")
    print(f"📊 Known Malicious Relay Detection Statistics (LightGBM)")
    print(f"=================================================================")
    # 排除维度错误的恶意中继
    mal_relays_valid = [ip for ip in known_mal_relays if ip not in mal_relay_invalid_dim]
    mal_relays_detected = [r for r in mal_prob_records if r['is_detected']]
    mal_relays_missed = [r for r in mal_prob_records if not r['is_detected']]
    
    # 打印关键指标
    print(f"Total known malicious relays: {len(known_mal_relays)}")
    print(f"Valid dimension (in detection data): {len(mal_relays_valid)}")
    print(f"Invalid dimension (filtered): {len(mal_relay_invalid_dim)}")
    print(f"Detected: {len(mal_relays_detected)} | Missed: {len(mal_relays_missed)}")
    if len(mal_relays_valid) > 0:
        recall_rate = (len(mal_relays_detected) / len(mal_relays_valid)) * 100
        print(f"Recall rate (for valid): {recall_rate:.2f}%")
    else:
        print(f"Recall rate: N/A (no valid known malicious relays in detection data)")
    
    # 打印每个已知恶意中继的详细结果
    print(f"\n📋 Detailed Prediction for Known Malicious Relays:")
    if not mal_prob_records:
        print("No known malicious relays found in detection data")
    else:
        for idx, record in enumerate(mal_prob_records, 1):
            status = "✅ Detected" if record['is_detected'] else "❌ Missed"
            print(f"{idx:2d}. IP: {record['ip_port']:20s} | Probability: {record['probability']:6.4f} | {status}")
    
    # 步骤10：保存结果
    print(f"\n💾 Saving results...")
    # 按概率降序排序
    sorted_suspicious = sorted(suspicious_relays.items(), key=lambda x: x[1], reverse=True)
    
    # 保存带评分的可疑中继
    with open(output_file, 'w', encoding='utf-8') as f:
        # 写入表头
        f.write(f"# Suspicious Relays (LightGBM model) | Threshold={threshold} | Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Model path: {os.path.basename(lgb_model_path)}\n")
        f.write(f"# IP:Port | Malicious Probability\n")
        f.write(f"# Total: {len(sorted_suspicious)}\n")
        # 写入数据
        for ip_port, prob in sorted_suspicious:
            f.write(f"{ip_port} | {prob}\n")
    
    # 保存恶意中继预测详情
    mal_detail_file = os.path.splitext(output_file)[0] + "_malicious_detail.txt"
    with open(mal_detail_file, 'w', encoding='utf-8') as f:
        f.write(f"Known Malicious Relay Prediction Details (LightGBM model)\n")
        f.write(f"Model used: {os.path.basename(lgb_model_path)}\n")
        f.write(f"Threshold: {threshold}\n")
        f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"=================================================================\n")
        f.write(f"Total known malicious relays: {len(known_mal_relays)}\n")
        f.write(f"Valid dimension (in detection data): {len(mal_relays_valid)}\n")
        f.write(f"Detected: {len(mal_relays_detected)} | Missed: {len(mal_relays_missed)}\n")
        if len(mal_relays_valid) > 0:
            f.write(f"Recall rate: {recall_rate:.2f}%\n")
        f.write(f"\nDetailed Records:\n")
        for record in mal_prob_records:
            status = "Detected" if record['is_detected'] else "Missed"
            f.write(f"IP: {record['ip_port']} | Probability: {record['probability']} | Status: {status}\n")
    
    print(f"✅ Suspicious relays saved to: {output_file} (total: {len(sorted_suspicious)})")
    print(f"✅ Malicious relay details saved to: {mal_detail_file}")
    print(f"\n🎉 Detection completed!")

if __name__ == "__main__":
    # 核心参数配置（指向训练好的LightGBM相关文件）
    LGB_MODEL_PATH = os.path.join(BASE_DIR, "adversarial_learning/trained_models/lightgbm_model.pkl")
    SCALER_PATH = os.path.join(BASE_DIR, "adversarial_learning/trained_models/standard_scaler.pkl")
    PROCESSOR_PATH = os.path.join(BASE_DIR, "adversarial_learning/trained_models/feature_processor.pkl")
    FEATURE_DIR = os.path.join(BASE_DIR, "adversarial_learning/feature_2026_01")  # 待检测的特征数据目录
    OUTPUT_FILE = "suspicious_relays_lightgbm.txt"  # LightGBM检测结果输出文件
    MAL_RELAY_PATH = os.path.join(BASE_DIR, "feature_attract/mal_ip_port_list_2026_01.txt")  # 已知恶意中继列表
    DETECTION_THRESHOLD = 0.1  # 与训练时一致的判定阈值（建议使用训练时的阈值）
    
    # 启动检测
    detect_suspicious_relays(
        lgb_model_path=LGB_MODEL_PATH,
        scaler_path=SCALER_PATH,
        processor_path=PROCESSOR_PATH,
        feature_dir=FEATURE_DIR,
        output_file=OUTPUT_FILE,
        threshold=DETECTION_THRESHOLD,
        mal_relay_path=MAL_RELAY_PATH
    )