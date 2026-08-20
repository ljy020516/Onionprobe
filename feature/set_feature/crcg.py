#!/usr/bin/env python3
import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# CRCG特征提取一体化脚本（支持单个月份）
import os
import sys
import argparse
import subprocess
import time
from pathlib import Path
from datetime import datetime

def run_command(cmd, description, verbose=False):
    """运行命令并显示进度"""
    print(f"\n{'='*60}")
    print(f"正在执行: {description}")
    if verbose:
        print(f"命令: {' '.join(cmd)}")
    print(f"{'='*60}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if result.stdout and verbose:
            print(result.stdout)
        print(f"✅ {description} 执行成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} 执行失败")
        if verbose:
            print(f"错误信息: {e.stderr}")
        return False
    except Exception as e:
        print(f"❌ {description} 执行出错: {str(e)}")
        return False

def month_already_processed(feature_file):
    """检查某个月份是否已经提取了最终特征"""
    return os.path.exists(feature_file)

def generate_months(start_year, start_month, end_year, end_month):
    """生成月份列表"""
    months = []
    current_year, current_month = start_year, start_month
    while (current_year < end_year) or (current_year == end_year and current_month <= end_month):
        months.append((current_year, current_month))
        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1
    return months

def process_single_month(year, month, args):
    """处理单个月份的数据"""
    # 定义该月份的特征文件路径
    feature_file = f"{args.output_root}/set_feature/feature/set_feature_{year}_{month}.json"
    
    # 检查是否已存在最终特征文件
    if args.skip_existing and month_already_processed(feature_file):
        print(f"✅ {year} 年 {month} 月的特征已存在，跳过处理")
        return 0, 1, []  # processed, skipped, failed

    month_start_time = time.time()
    failed_months = []

    # 1. 解析共识文件 (parse_consensus.py)
    consensus_output_dir = f"{args.output_root}/set_feature/consensus_data"
    
    cmd1 = [
        "python", "parse_consensus.py",
        "--year", str(year),
        "--month", str(month),
        "--output_dir", consensus_output_dir
    ]
    if not run_command(cmd1, f"解析 {year} 年 {month} 月共识文件", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months

    # 2. 解析描述符文件 (parse_descriptors.py)
    descriptor_output_dir = f"{args.output_root}/set_feature/descriptor_data"
    
    cmd2 = [
        "python", "parse_descriptors.py",
        "--year", str(year),
        "--month", str(month),
        "--output_dir", descriptor_output_dir
    ]
    if not run_command(cmd2, f"解析 {year} 年 {month} 月描述符文件", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    # 3. 获取中继的测绘信息 (ip_map.py)
    consensus_simple_output = f"{consensus_output_dir}/{year}_{month:02d}_relays.txt"
    descriptor_output = f"{descriptor_output_dir}/{year}_{month:02d}.json"
    
    cmd3 = [
        "python", "ip_map.py",
        "--input_file", descriptor_output,
        "--output_file", descriptor_output
    ]
    if not run_command(cmd3, f"获取 {year} 年 {month} 月中继测绘信息", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    every_month_output_dir = f"{args.output_root}/set_feature/every_month"
    
    # 4. 获取每个月的所有中继 (every_month.py)
    # 注意：这里我们只需要确保当前月份之前的数据存在
    cmd4 = [
        "python", "every_month.py",
        "--start_year", "2022",
        "--start_month", "12",
        "--end_year", str(year),
        "--end_month", str(month),
        "--consensus_root_dir", args.dataset_root,
        "--output_dir", every_month_output_dir
    ]
    if not run_command(cmd4, f"获取每月所有中继（至 {year} 年 {month} 月）", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    # 5. 获取所有中继的指纹 (all_fingerprint.py)
    fingerprint_output = f"{args.output_root}/relay_fingerprints_result_{year}.txt"
    
    cmd5 = [
        "python", "all_fingerprint.py",
        "--relays_path", consensus_simple_output,
        "--dataset_root", args.dataset_root,
        "--output_path", fingerprint_output
    ]
    if not run_command(cmd5, f"获取 {year} 年 {month} 月所有中继指纹", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months

    # 6. 获取所有恶意中继的指纹 (mal_fingerprint.py)
    mal_fingerprint_input = f"{args.output_root}/malfinger.txt"
    mal_fingerprint_output = f"{args.output_root}/mal_fps_{year}.txt"
    
    cmd6 = [
        "python", "mal_fingerprint.py",
        "--relay_fps_path", fingerprint_output,
        "--malicious_fps_path", mal_fingerprint_input,
        "--output_path", mal_fingerprint_output
    ]
    if not run_command(cmd6, f"获取 {year} 年恶意中继指纹", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months

    # 7. 移除每月恶意中继得到每月正常中继 (remove_every_mal.py)
    cmd7 = [
        "python", "remove_every_mal.py",
        "--every_month_dir", every_month_output_dir,
        "--malicious_txt", mal_fingerprint_output
    ]
    if not run_command(cmd7, f"移除每月恶意中继", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months

    # 8. 计算每月正常中继属性分布 (distribution.py)
    distribution_output = f"{args.output_root}/set_feature/distribution_{year}.txt"
    detail_files = [
        f"{descriptor_output_dir}/{year}.json",
        f"{descriptor_output_dir}/relay_info_results.json"
    ]
    
    # 确定结束年月：使用上一个月，处理1月特殊情况
    dist_end_year = year if month > 1 else year - 1
    dist_end_month = month - 1 if month > 1 else 12
    
    cmd8 = [
        "python", "distribution.py",
        "--base_dir", every_month_output_dir,
        "--detail_files"
    ] + detail_files + [
        "--output_file", distribution_output,
        "--start_year", "2022",
        "--start_month", "12",
        "--end_year", str(dist_end_year),
        "--end_month", str(dist_end_month)
    ]
    if not run_command(cmd8, f"计算每月正常中继属性分布（至 {year} 年 {month} 月）", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    # 9. 获取结构化信息的特征 (structural_feature.py)
    consensus_full_output = f"{consensus_output_dir}/{year}_{month:02d}_first_last.txt"
    structural_feature_output = f"{args.output_root}/set_feature/feature/set_feature_{year}_{month}.json"
    debug_log = f"{args.output_root}/set_feature/debug.log"

    # 检point：确认前置文件存在
    if not os.path.exists(descriptor_output):
        print(f"❌ 中继详情文件不存在: {descriptor_output}")
        failed_months.append((year, month))
        return 0, 0, failed_months
    if not os.path.exists(consensus_full_output):
        print(f"❌ 共识 first_last 文件不存在: {consensus_full_output}")
        failed_months.append((year, month))
        return 0, 0, failed_months
    if not os.path.exists(distribution_output):
        print(f"❌ 分布统计文件不存在: {distribution_output}")
        failed_months.append((year, month))
        return 0, 0, failed_months

    cmd9 = [
        "python", "structural_feature.py",
        "--relay_info_file", descriptor_output,
        "--relay_first_file", consensus_full_output,
        "--distribution_file", distribution_output,
        "--output_file", structural_feature_output,
        "--debug_log", debug_log
    ]
    if not run_command(cmd9, f"获取 {year} 年 {month} 月结构化信息特征", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    # 10. 获取非结构化信息的特征 (textual_feature.py)
    cmd10 = [
        "python", "textual_feature.py",
        "--relay_info_path", descriptor_output,
        "--set_feature_path", structural_feature_output
    ]
    if not run_command(cmd10, f"获取 {year} 年 {month} 月非结构化信息特征", args.verbose):
        failed_months.append((year, month))
        return 0, 0, failed_months
    
    # 该月份处理完成
    month_elapsed_time = time.time() - month_start_time
    print(f"\n{'='*60}")
    print(f"🎉 {year} 年 {month} 月 CRCG特征提取完成!")
    print(f"耗时: {month_elapsed_time:.2f} 秒 ({month_elapsed_time/60:.2f} 分钟)")
    print(f"最终特征文件: {structural_feature_output}")
    print(f"{'='*60}")
    
    return 1, 0, []  # processed, skipped, failed


def main():
    parser = argparse.ArgumentParser(description='CRCG特征提取一体化脚本（支持单个月份）')
    parser.add_argument('--year', type=int, required=True, help='年份')
    parser.add_argument('--month', type=int, required=True, help='月份')
    parser.add_argument('--dataset_root', type=str, default=os.path.join(BASE_DIR, 'dataset'), 
                        help='数据集根目录路径')
    parser.add_argument('--output_root', type=str, default=os.path.join(BASE_DIR, 'feature_attract'), 
                        help='输出根目录路径')
    parser.add_argument('--skip_existing', action='store_true', 
                        help='跳过已存在的特征文件')
    parser.add_argument('--verbose', action='store_true',
                        help='显示详细命令输出')
    
    args = parser.parse_args()
    
    # 参数验证
    if args.year < 2000 or args.year > 2030:
        print("错误: 年份必须在2000-2030之间")
        return
        
    if not (1 <= args.month <= 12):
        print("错误: 月份必须在1-12之间")
        return
    
    print(f"计划处理 {args.year} 年 {args.month} 月")
    
    # 创建必要的目录
    output_dirs = [
        f"{args.output_root}/set_feature/consensus_data",
        f"{args.output_root}/set_feature/descriptor_data",
        f"{args.output_root}/set_feature/every_month",
        f"{args.output_root}/set_feature/feature"
    ]
    
    for dir_path in output_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"确保目录存在: {dir_path}")
    
    total_start_time = time.time()
    processed_months = 0
    skipped_months = 0
    failed_months = []
    
    # 处理指定月份
    year, month = args.year, args.month
    print(f"\n{'#'*80}")
    print(f"开始处理 {year} 年 {month} 月")
    print(f"{'#'*80}")
    
    # 调用处理函数
    processed_months, skipped_months, failed_months = process_single_month(year, month, args)

    # 总结
    total_elapsed_time = time.time() - total_start_time
    print(f"\n{'#'*80}")
    print(f"📊 CRCG特征提取全流程总结")
    print(f"{'#'*80}")
    print(f"计划处理月份: 1 个")
    print(f"成功处理月份: {processed_months} 个")
    print(f"跳过已存在月份: {skipped_months} 个")
    print(f"处理失败月份: {len(failed_months)} 个")
    
    if failed_months:
        print(f"失败的月份: {', '.join([f'{y}-{m:02d}' for y, m in failed_months])}")
    
    print(f"总耗时: {total_elapsed_time:.2f} 秒 ({total_elapsed_time/60:.2f} 分钟)")
    print(f"{'#'*80}")

if __name__ == "__main__":
    main()