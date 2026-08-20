import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import json
import os
from shutil import copy2

# 配置参数
FILE_PATH = os.path.join(BASE_DIR, "feature_attract/bandwidth_feature/all_feature/relays_features_batch_102.json")
TARGET_GROUP = "group3"
TARGET_GROUP_ID = 30001

def main():
    # 检查文件是否存在
    if not os.path.exists(FILE_PATH):
        print(f"错误：文件 {FILE_PATH} 不存在")
        return
    
    # 创建备份
    backup_path = f"{FILE_PATH}.backup"
    try:
        copy2(FILE_PATH, backup_path)
        print(f"已创建备份文件：{backup_path}")
    except Exception as e:
        print(f"创建备份失败：{str(e)}")
        return
    
    # 读取JSON数据
    try:
        with open(FILE_PATH, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            print("错误：JSON文件内容不是数组格式")
            return
    except Exception as e:
        print(f"读取JSON文件失败：{str(e)}")
        return
    
    # 查找目标中继的位置
    target_index = None
    for i, relay in enumerate(data):
        # 检查是否包含必要的键
        if "group" in relay and "group_id" in relay:
            if relay["group"] == TARGET_GROUP and relay["group_id"] == TARGET_GROUP_ID:
                target_index = i
                break
    
    if target_index is None:
        print(f"未找到 group: {TARGET_GROUP}, group_id: {TARGET_GROUP_ID} 的中继数据")
        return
    
    # 截取目标位置之前的数据
    filtered_data = data[:target_index]
    removed_count = len(data) - len(filtered_data)
    print(f"已删除 {removed_count} 条中继数据（从索引 {target_index} 开始）")
    
    # 写回处理后的数据
    try:
        with open(FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(filtered_data, f, ensure_ascii=False, indent=2)
        print(f"文件处理完成，保存至：{FILE_PATH}")
    except Exception as e:
        print(f"写入文件失败：{str(e)}")
        # 尝试恢复备份
        try:
            copy2(backup_path, FILE_PATH)
            print("已恢复原始文件")
        except:
            print("恢复原始文件失败，请手动检查")

if __name__ == "__main__":
    main()
