import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

import os

# -------------------------- 1. 配置文件路径 --------------------------
# 原文件路径（根据你的实际路径调整，若路径正确可直接使用）
input_file_path = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_2025.txt")
# 输出文件路径（在原路径基础上加"_last720"后缀，避免覆盖原文件）
output_file_path = os.path.join(BASE_DIR, "feature_attract/time_feature/all_relays_time_sequences_last720_2025.txt")

# -------------------------- 2. 批量处理每行数据 --------------------------
try:
    # 打开原文件读取，新文件写入
    with open(input_file_path, "r", encoding="utf-8") as in_f, \
         open(output_file_path, "w", encoding="utf-8") as out_f:
        
        # 逐行处理（跳过可能的空行或注释行）
        for line_num, line in enumerate(in_f, 1):
            line = line.strip()  # 去除行首尾空格/换行符
            if not line or line.startswith("#"):  # 跳过空行或注释行
                out_f.write(line + "\n")  # 保留注释/空行格式
                continue
            
            # 拆分 "ip_port" 和 "序列"（按制表符分割，确保只分一次）
            parts = line.split("\t", 1)
            if len(parts) != 2:  # 跳过格式异常的行
                print(f"警告：第{line_num}行格式异常，已跳过 -> {line}")
                continue
            ip_port, seq_str = parts
            
            # 解析序列（去掉方括号，按逗号分割为整数列表）
            try:
                # 处理序列字符串：[0,0,1,...] -> 去掉[] -> 分割为字符串列表 -> 转整数
                seq_list = list(map(int, seq_str.strip("[]").split(",")))
                # 验证原序列长度（确保是2160，避免异常数据）
                if len(seq_list) != 2160:
                    print(f"警告：第{line_num}行序列长度≠2160（实际{len(seq_list)}），已跳过 -> {ip_port}")
                    continue
                
                # 截取后三分之一（最后720个元素）
                seq_last720 = seq_list[1440:]  # 2160-720=1440，从索引1440到末尾
                # 验证截取后长度（确保是720）
                if len(seq_last720) != 720:
                    print(f"警告：第{line_num}行截取后长度≠720，已跳过 -> {ip_port}")
                    continue
                
                # 重新格式化为原序列字符串格式（[x,x,x,...]）
                seq_last720_str = "[" + ",".join(map(str, seq_last720)) + "]"
                # 按原格式写入新文件（ip_port + 制表符 + 新序列）
                out_f.write(f"{ip_port}\t{seq_last720_str}\n")
            
            except Exception as e:  # 捕获序列解析异常（如格式错误）
                print(f"警告：第{line_num}行序列解析失败，已跳过 -> {ip_port}，错误：{str(e)}")
                continue
    
    print(f"处理完成！截取后的数据已保存到：\n{output_file_path}")
    print(f"关键信息：原序列长度2160 → 截取后长度720（索引1440-2159）")

except FileNotFoundError:
    print(f"错误：原文件不存在，请检查路径 -> {input_file_path}")
except PermissionError:
    print(f"错误：无文件读写权限，请检查路径权限 -> {input_file_path}")
except Exception as e:
    print(f"处理过程中发生未知错误：{str(e)}")