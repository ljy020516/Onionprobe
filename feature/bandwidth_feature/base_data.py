#!/usr/bin/env python3
import argparse

def main():
    parser = argparse.ArgumentParser(description="处理中继基础数据文件")
    parser.add_argument("--input_file", type=str, required=True, help="输入文件路径")
    parser.add_argument("--output_file", type=str, required=True, help="输出文件路径")
    
    args = parser.parse_args()
    
    try:
        # 读取输入文件内容
        with open(args.input_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        processed_lines = []
        for line in lines:
            # 去除首尾空白并按制表符分割
            parts = line.strip().split('\t')
            
            # 确保每行有三个字段
            if len(parts) >= 3:
                ip_port = parts[0]
                last_consensus_path = parts[2]
                
                # 从路径中提取文件名（最后一部分）
                # 例如从"/xxx/2025-06-17-21-00-00-consensus"中提取"2025-06-17-21-00-00-consensus"
                filename = last_consensus_path.split('/')[-1]
                
                # 去除文件名中的"-consensus"后缀，得到时间部分
                time_part = filename.replace('-consensus', '')
                
                # 组合结果并添加到列表
                processed_lines.append(f"{ip_port}\t{time_part}\n")
            else:
                print(f"跳过格式不正确的行: {line.strip()}")
        
        # 将处理结果写入输出文件
        with open(args.output_file, 'w', encoding='utf-8') as f:
            f.writelines(processed_lines)
        
        print(f"处理完成，结果已保存到: {args.output_file}")

    except FileNotFoundError:
        print(f"错误：找不到文件 {args.input_file}")
    except Exception as e:
        print(f"处理过程中发生错误：{str(e)}")

if __name__ == "__main__":
    main()
