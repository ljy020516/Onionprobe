import os
from tqdm import tqdm

# 配置
TARGET_STRING = "1.1.162.88 9001"  # 要查找的字符串
SEARCH_DIR = r"D:\paper\darknet\dataset"  # 根目录


def find_string_in_files():
    """在目标目录中递归查找包含指定字符串的文件（第一个匹配的文件）"""
    print(f"开始在 {SEARCH_DIR} 中查找字符串：{TARGET_STRING}")
    
    # 先收集所有文件路径（用于进度条）
    all_files = []
    for root, dirs, files in os.walk(SEARCH_DIR):
        for file in files:
            # 只处理可能的文本文件（共识/带宽文件）
            if "consensus" in file.lower() or "bandwidth" in file.lower():
                all_files.append(os.path.join(root, file))
    
    print(f"共发现 {len(all_files)} 个待检查文件，开始查找...")
    
    # 遍历文件查找字符串
    for file_path in tqdm(all_files, desc="查找文件", unit="个"):
        try:
            # 读取文件内容（按文本处理）
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                # 检查是否包含目标字符串
                if TARGET_STRING in content:
                    print(f"\n===== 找到匹配文件 =====")
                    print(f"文件路径：{file_path}")
                    print(f"包含字符串：{TARGET_STRING}")
                    return  # 找到第一个后立即停止
        except Exception as e:
            # 忽略读取错误（如二进制文件、权限问题）
            continue
    
    # 未找到的情况
    print(f"\n未在 {SEARCH_DIR} 目录下的任何文件中找到字符串：{TARGET_STRING}")


if __name__ == "__main__":
    find_string_in_files()