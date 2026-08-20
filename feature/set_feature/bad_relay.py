import os

def filter_malicious_relays(malicious_fp_path, relay_fp_path, output_path):
    """
    筛选包含恶意指纹的中继节点
    
    参数:
    malicious_fp_path: 恶意指纹文件路径
    relay_fp_path: 中继指纹对应文件路径
    output_path: 结果输出文件路径
    """
    # 读取恶意指纹并存储在集合中，便于快速查找
    malicious_fingerprints = set()
    try:
        with open(malicious_fp_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 去除行首尾的空白字符（包括换行符）
                fingerprint = line.strip()
                if fingerprint:  # 跳过空行
                    malicious_fingerprints.add(fingerprint)
        
        print(f"成功读取 {len(malicious_fingerprints)} 个恶意指纹")
    except FileNotFoundError:
        print(f"错误：找不到恶意指纹文件 {malicious_fp_path}")
        return
    except Exception as e:
        print(f"读取恶意指纹文件时出错：{str(e)}")
        return
    
    # 处理中继指纹文件，筛选出包含恶意指纹的中继
    malicious_relays = []
    total_relays = 0
    
    try:
        with open(relay_fp_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:  # 跳过空行
                    continue
                
                total_relays += 1
                
                # 分割中继信息和指纹部分（假设使用制表符分隔）
                parts = line.split('\t')
                if len(parts) != 2:
                    print(f"警告：格式不正确的行 - {line}")
                    continue
                
                relay_info, fingerprints_str = parts
                
                # 提取所有指纹（去除时间信息）
                fingerprints = []
                for fp_entry in fingerprints_str.split(','):
                    # 找到第一个'('的位置，提取括号前的指纹部分
                    bracket_index = fp_entry.find('(')
                    if bracket_index != -1:
                        fingerprint = fp_entry[:bracket_index].strip()
                    else:
                        fingerprint = fp_entry.strip()
                    
                    if fingerprint:
                        fingerprints.append(fingerprint)
                
                # 检查是否包含恶意指纹
                has_malicious = False
                for fp in fingerprints:
                    if fp in malicious_fingerprints:
                        has_malicious = True
                        break
                
                if has_malicious:
                    malicious_relays.append(line)
        
        print(f"共处理 {total_relays} 个中继，发现 {len(malicious_relays)} 个包含恶意指纹的中继")
    except FileNotFoundError:
        print(f"错误：找不到中继指纹文件 {relay_fp_path}")
        return
    except Exception as e:
        print(f"处理中继指纹文件时出错：{str(e)}")
        return
    
    # 保存结果到输出文件
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            for relay in malicious_relays:
                f.write(relay + '\n')
        
        print(f"结果已保存到 {output_path}")
    except Exception as e:
        print(f"保存结果文件时出错：{str(e)}")
        return

if __name__ == "__main__":
    # 配置文件路径
    malicious_fingerprint_path = "D:/paper/darknet/malicious_node/2023/fingerprint.txt"
    relay_fingerprint_path = "D:/paper/darknet/feature_attract/relay_fingerprints_result.txt"  # 请替换为你的中继指纹对应文件的实际路径
    output_file_path = "malicious_relays_result.txt"   # 结果输出文件路径
    
    # 调用函数进行筛选
    filter_malicious_relays(malicious_fingerprint_path, relay_fingerprint_path, output_file_path)
