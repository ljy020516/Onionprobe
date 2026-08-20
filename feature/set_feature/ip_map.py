#!/usr/bin/env python3
import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# 中继IP信息批量查询工具
# 支持通过命令行参数指定输入输出文件路径

import requests
import json
import time
import socket
import argparse
import os
from typing import List, Dict

# 配置参数（可根据实际需求修改）
API_URL = "http://ip-api.com/json/"  # ip-api接口地址
MAX_REQUESTS_PER_MINUTE = 45  # 每分钟最大请求数（遵循ip-api限制）
REQUEST_DELAY = 60 / MAX_REQUESTS_PER_MINUTE  # 每次请求间隔时间（秒）
MAX_RELAYS_TO_PROCESS = 40000  # 最多处理的中继数量


def validate_ip_address(ip: str) -> bool:
    """验证IP地址格式是否有效"""
    try:
        socket.inet_aton(ip)
        return True
    except socket.error:
        return False


def parse_input_file(file_path: str) -> List[Dict[str, str]]:
    """解析输入文件，提取所有中继信息"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            relays_data = json.load(f)
        
        print(f"成功加载文件，共{len(relays_data)}条记录")
        return relays_data
    
    except FileNotFoundError:
        print(f"错误：输入文件不存在（{file_path}）")
        exit(1)
    except Exception as e:
        print(f"解析文件出错：{str(e)}")
        exit(1)


def load_existing_data(json_file_path: str) -> Dict[str, Dict]:
    """加载现有的JSON数据文件，构建以ip:port为键的字典"""
    if not os.path.exists(json_file_path):
        print(f"提示：现有数据文件不存在（{json_file_path}），将全部进行查询")
        return {}
    
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        
        # 构建以ip:port为键的字典以便快速查找
        existing_dict = {}
        for item in existing_data:
            if "ip" in item and "port" in item:
                key = f"{item['ip']}:{item['port']}"
                existing_dict[key] = item
        
        print(f"成功加载现有数据文件，共包含{len(existing_dict)}个中继信息")
        return existing_dict
    
    except Exception as e:
        print(f"警告：加载现有数据文件失败（{str(e)}），将全部进行查询")
        return {}


def query_ip_details(ip: str) -> Dict[str, str]:
    """查询IP的location（国家+地区）和org信息"""
    try:
        # 仅请求需要的字段以提高效率
        params = {"fields": "status,message,country,regionName,org"}
        response = requests.get(f"{API_URL}{ip}", params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data.get("status") != "success":
            error_msg = data.get("message", "未知错误")
            return {"location": "查询失败", "org": f"失败原因：{error_msg}"}
        
        # 合并国家和地区
        country = data.get("country", "").strip()
        region = data.get("regionName", "").strip()
        location_parts = [part for part in [country, region] if part]
        location = ", ".join(location_parts) if location_parts else "未知位置"
        
        # 获取组织信息
        org = data.get("org", "未知组织").strip() or "未知组织"
        
        return {"location": location, "org": org}
    
    except requests.exceptions.HTTPError as e:
        if "429" in str(e):
            # 处理限流：等待1分钟后重试
            print(f"IP {ip} 触发限流，等待60秒后重试...")
            time.sleep(60)
            return query_ip_details(ip)
        return {"location": "查询失败", "org": f"HTTP错误：{str(e)}"}
    except requests.exceptions.Timeout:
        return {"location": "查询失败", "org": "请求超时"}
    except Exception as e:
        return {"location": "查询失败", "org": f"错误：{str(e)}"}


def append_to_json_file(item: Dict, file_path: str):
    """将单条记录追加写入到JSON文件中（通过读取、追加、重新写入的方式保持JSON格式）"""
    try:
        data = []
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
            except json.JSONDecodeError:
                # 如果文件损坏，尝试备份并重新开始
                print(f"警告：文件 {file_path} 格式损坏，已备份并重新创建")
                os.rename(file_path, f"{file_path}.bak")
        
        # 检查是否已存在相同ip:port的记录，如果存在则替换
        key_to_update = f"{item.get('ip', '')}:{item.get('port', '')}"
        updated = False
        for i, existing_item in enumerate(data):
            if existing_item.get('ip') == item.get('ip') and existing_item.get('port') == item.get('port'):
                data[i] = item
                updated = True
                break
                
        if not updated:
            data.append(item)
            
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            
    except Exception as e:
        print(f"写入文件失败：{str(e)}")

def batch_process_relays(relays: List[Dict[str, str]], existing_data: Dict[str, Dict], output_file: str, existing_info_file: str, update_existing: bool) -> List[Dict[str, str]]:
    """批量处理所有中继，优先使用现有数据，否则查询新数据，查到即写入"""
    results = []
    total = len(relays)
    
    print(f"开始处理中继信息（共{total}个中继）")
    
    # 统计信息
    queried = 0
    failed = 0
    skipped = 0
    
    for i, relay in enumerate(relays, 1):
        ip = relay.get("ip", "")
        port = relay.get("port", "")
        
        print(f"处理 {i}/{total}：{ip}:{port}")
        
        # 检查relay是否已经有location和org属性且非空
        has_location = relay.get("location") and relay.get("location") != ""
        has_org = relay.get("org") and relay.get("org") != ""
        
        # 检查是否在existing_data中已有完整信息
        key = f"{ip}:{port}"
        in_existing = False
        if key in existing_data:
            existing_item = existing_data[key]
            if existing_item.get("location") and existing_item.get("org") and existing_item.get("location") != "查询失败":
                has_location = True
                has_org = True
                in_existing = True
                # 将现有数据中的location和org补充到当前relay中
                relay["location"] = existing_item["location"]
                relay["org"] = existing_item["org"]
        
        # 如果已有完整信息，直接使用
        if has_location and has_org:
            results.append(relay)
            append_to_json_file(relay, output_file)
            skipped += 1
            print(f"  -> 已有完整信息，跳过")
            continue
            
        # 对于缺少location或org属性的中继，直接进行API查询
        try:
            details = query_ip_details(ip)
            
            # 整合结果
            result_entry = relay.copy()
            result_entry.update({
                "location": details["location"],
                "org": details["org"]
            })
            results.append(result_entry)
            queried += 1
            print(f"  -> 查询成功: {details['location']}, {details['org']}")
            
            # 立刻写入输出文件
            append_to_json_file(result_entry, output_file)
            
            # 如果启用了更新现有库，也立刻更新到现有库
            if update_existing and existing_info_file:
                append_to_json_file(result_entry, existing_info_file)
                # 同时更新内存中的字典，避免重复查询
                existing_data[key] = result_entry
            
            # 控制请求速率
            if i < total:
                time.sleep(REQUEST_DELAY)
                
        except Exception as e:
            print(f"  -> 查询失败: {str(e)}")
            failed += 1
            result_entry = relay.copy()
            result_entry.update({
                "location": "查询失败",
                "org": f"错误：{str(e)}"
            })
            results.append(result_entry)
            # 失败记录也写入文件，避免下次重复查询
            append_to_json_file(result_entry, output_file)
    
    print(f"\n处理完成统计:")
    print(f"  已有完整信息: {skipped}")
    print(f"  新查询成功: {queried}")
    print(f"  查询失败: {failed}")
    
    return results


def update_existing_data_file(results: List[Dict[str, str]], existing_json_path: str):
    """将新查询到的数据更新到原始数据文件中"""
    # 加载现有数据
    try:
        if os.path.exists(existing_json_path):
            with open(existing_json_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
        else:
            existing_data = []
    except Exception as e:
        print(f"警告：加载现有数据文件失败（{str(e)}），将创建新文件")
        existing_data = []
    
    print(f"调试信息 - update_existing_data_file:")
    print(f"   • 输入结果数量: {len(results)}")
    print(f"   • 现有数据文件中的记录数: {len(existing_data)}")
    
    # 创建索引便于查找
    existing_dict = {}
    for item in existing_data:
        if "ip" in item and "port" in item:
            key = f"{item['ip']}:{item['port']}"
            existing_dict[key] = item
    
    print(f"   • 构建的现有数据字典大小: {len(existing_dict)}")
    
    # 更新或添加数据
    updated_entries_count = 0
    added_entries_count = 0
    
    for item in results:
        ip = item.get("ip", "")
        port = item.get("port", "")
        key = f"{ip}:{port}"
        
        # 检查是否需要更新
        location = item.get("location", "")
        org = item.get("org", "")
        
        # 如果该中继已在现有数据中
        if key in existing_dict:
            # 更新location和org字段
            if location and location != "":
                existing_dict[key]["location"] = location
            if org and org != "":
                existing_dict[key]["org"] = org
            updated_entries_count += 1
            print(f"  更新了中继: {key}")
        else:
            # 添加新条目：创建包含所有必要字段的新字典
            new_entry = {
                "ip": item["ip"],
                "port": item["port"],
                "nickname": item.get("nickname", ""),
                "tor_version": item.get("tor_version", ""),
                "platform": item.get("platform", ""),
                "contactinfo": item.get("contactinfo", ""),
                "location": location,
                "org": org
            }
            # 确保保留结果中的所有其他属性
            for k, v in item.items():
                if k not in new_entry:
                    new_entry[k] = v
                    
            existing_dict[key] = new_entry
            added_entries_count += 1
            print(f"  添加了新中继: {key}")
    
    # 转换回列表
    updated_data = list(existing_dict.values())
    
    # 保存更新后的数据
    try:
        with open(existing_json_path, 'w', encoding='utf-8') as f:
            json.dump(updated_data, f, ensure_ascii=False, indent=2)
        print(f"\n已将新查询的数据更新到原始数据文件: {existing_json_path}")
        print(f"更新条目数: {updated_entries_count}")
        print(f"新增条目数: {added_entries_count}")
    except Exception as e:
        print(f"更新原始数据文件失败：{str(e)}")


def save_results_to_json(results: List[Dict[str, str]], output_path: str):
    """将结果保存为JSON文件"""
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存至：{output_path}")
    except Exception as e:
        print(f"保存JSON失败：{str(e)}")
        exit(1)



def main():
    parser = argparse.ArgumentParser(description="中继IP信息批量查询工具")
    parser.add_argument("--input_file", type=str, required=True, 
                        help="输入文件路径（包含中继IP和端口信息）")
    parser.add_argument("--existing_info_file", type=str, default=os.path.join(BASE_DIR, "feature_attract/set_feature/descriptor_data/relay_info_results.json"),
                        help="现有信息文件路径")
    parser.add_argument("--output_file", type=str, required=True, 
                        help="输出文件路径")
    parser.add_argument("--update_existing", action="store_true", default=True,
                        help="是否将新查询的数据更新到原始数据文件中（默认启用）")
    parser.add_argument("--no-update_existing", action="store_false", dest="update_existing",
                        help="禁用更新原始数据文件功能")
    
    args = parser.parse_args()
    
    print("===== 中继IP信息批量查询工具 =====")
    
    # 1. 解析输入文件
    relay_list = parse_input_file(args.input_file)
    if not relay_list:
        print("没有有效中继信息，程序退出")
        exit(0)
    
    # 2. 加载现有数据
    existing_data = load_existing_data(args.existing_info_file)
    
    # 3. 批量处理中继信息
    results = batch_process_relays(relay_list, existing_data, args.output_file, args.existing_info_file, args.update_existing)
    
    # 4. (步骤4和5不再需要单独执行，因为已经在batch_process_relays中完成了即时写入)
    
    print("\n===== 处理完成 =====")


if __name__ == "__main__":
    main()