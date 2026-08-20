import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os
import json

def load_target_relays(filepath):
    relays = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                relays.add(line)
    return relays

def main():
    target_relays_path = os.path.join(BASE_DIR, "feature_attract/set_feature/consensus_data/2024_2025_all_relays.txt")
    out_path = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_2024_2025.txt")
    
    targets = load_target_relays(target_relays_path)
    print(f"Loaded {len(targets)} target relays.")
    
    # 查找这些文件
    files = [
        os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_last720.txt")
    ]
    for month in range(1, 13):
        files.append(os.path.join(BASE_DIR, f"feature_attract/time_feature/time_sequence/relays_time_sequences_2025-{month:02d}.txt"))
    
    # 我们只保留 720 长度的序列，如果有的话
    final_seqs = {}
    
    for filepath in files:
        if not os.path.exists(filepath):
            continue
        print(f"Processing {filepath}...")
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t')
                if len(parts) >= 2:
                    ip_port = parts[0].strip()
                    if ip_port in targets and ip_port not in final_seqs:
                        try:
                            seq = json.loads(parts[1])
                            # 如果该文件里的序列长度是720，直接保存
                            if len(seq) == 720:
                                final_seqs[ip_port] = seq
                            # 如果是2160或者其他长度，看怎么截取
                            # 注意：上面读取的 2025-01 是 720 长度，last720 也是 720 长度
                        except Exception as e:
                            pass
                            
    print(f"Found valid 720-length sequences for {len(final_seqs)} / {len(targets)} relays.")
    
    empty_seq = [0] * 720
    
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(f"# 格式：ip_port 在线时间序列（长度720，0=不在线，1=在线）\n")
        for ip_port in sorted(list(targets)):
            seq = final_seqs.get(ip_port, empty_seq)
            seq_str = json.dumps(seq, separators=(',', ':'))
            f.write(f"{ip_port}\t{seq_str}\n")
            
    print(f"Successfully wrote combined sequences to {out_path}")

if __name__ == '__main__':
    main()
