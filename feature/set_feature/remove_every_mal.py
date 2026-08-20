#!/usr/bin/env python3
import os
import argparse

def load_malicious_relays_from_txt(txt_path):
    """从TXT文件加载恶意中继"""
    malicious_relays = set()
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            # 跳过注释行
            if line.startswith('#'):
                continue
            # 分割行，获取IP_端口部分
            parts = line.strip().split('\t')
            if parts:
                # 将IP_端口转换为IP:端口格式
                relay = parts[0].replace('_', ':')
                malicious_relays.add(relay)
    return malicious_relays

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='从每月中继文件中移除恶意中继')
    parser.add_argument('--every_month_dir', type=str, required=True, 
                        help='每月中继文件目录路径')
    parser.add_argument('--malicious_txt', type=str, required=True, 
                        help='恶意中继TXT文件路径')
    
    args = parser.parse_args()
    
    # 加载恶意中继
    all_malicious_relays = load_malicious_relays_from_txt(args.malicious_txt)
    
    print(f"已加载 {len(all_malicious_relays)} 个恶意中继")
    
    # 遍历every_month目录下的所有txt文件
    for filename in os.listdir(args.every_month_dir):
        if filename.endswith('.txt'):
            file_path = os.path.join(args.every_month_dir, filename)
            print(f"处理文件: {file_path}")
            
            # 读取文件内容
            with open(file_path, 'r', encoding='utf-8') as f:
                relays = [line.strip() for line in f if line.strip()]
            
            # 过滤恶意中继
            clean_relays = [relay for relay in relays if relay not in all_malicious_relays]
            
            # 计算移除的数量
            removed_count = len(relays) - len(clean_relays)
            print(f"  移除了 {removed_count} 个恶意中继")
            
            # 写回过滤后的内容
            with open(file_path, 'w', encoding='utf-8') as f:
                for relay in clean_relays:
                    f.write(f"{relay}\n")

if __name__ == "__main__":
    main()