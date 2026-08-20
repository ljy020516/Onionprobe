import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import sys
import os

def main():
    suspicious_file = os.path.join(BASE_DIR, "adversarial_learning/suspicious_relays_discriminator_2026_02.txt")
    fingerprint_result_file = os.path.join(BASE_DIR, "feature_attract/relay_fingerprints_result_2026_02.txt")
    output_file = os.path.join(BASE_DIR, "torps-master/suspicious_fingerprint/suspicious_fingerprints_2026_02.txt")
    
    # 1. 提取可疑的 IP:Port
    suspicious_ips = set()
    with open(suspicious_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            ip_port = line.split('|')[0].strip()
            # 转成带下划线的格式以匹配指纹文件中的 1.1.1.1_9001
            ip_port_under = ip_port.replace(':', '_')
            suspicious_ips.add(ip_port_under)
            
    print(f"Loaded {len(suspicious_ips)} suspicious IP:Ports from Discriminator results.")

    # 2. 从指纹文件中找出它们的指纹
    target_fps = set()
    with open(fingerprint_result_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split('\t')
            if len(parts) >= 2:
                ip_port = parts[0].strip()
                if ip_port in suspicious_ips:
                    # 提取该 IP 所有的指纹
                    fp_info_list = parts[1:]
                    for fp_info in fp_info_list:
                        # fp_info 格式可能是: 0890C6EAC0BC82D05BE7628FF8E2F5984832E03A(2025-12-01...)
                        fp = fp_info.split('(')[0].strip().upper()
                        if len(fp) == 40: # 确保是合法的 40 位 16 进制指纹
                            target_fps.add(fp)

    print(f"Extracted {len(target_fps)} unique fingerprints for these suspicious relays.")

    # 3. 写入供 torps 使用的输入文件
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for fp in sorted(list(target_fps)):
            f.write(f"{fp}\n")
            
    print(f"✅ Successfully saved fingerprints to: {output_file}")

if __name__ == '__main__':
    main()
