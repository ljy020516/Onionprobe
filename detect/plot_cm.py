import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def plot_confusion_matrix(tp, fn, fp, tn, output_path="custom_confusion_matrix.png"):
    """
    绘制蓝色系混淆矩阵图并保存
    
    参数说明 (对应标准的二分类混淆矩阵):
    - tp (True Positive)  : 实际是恶意，预测也是恶意 (左下)
    - fn (False Negative) : 实际是恶意，但预测是正常 (右下) -> 漏报
    - fp (False Positive) : 实际是正常，但预测是恶意 (左上) -> 误报
    - tn (True Negative)  : 实际是正常，预测也是正常 (右上)
    
    注意：在 scikit-learn 中，混淆矩阵的坐标约定如下：
    [[TN, FP],
     [FN, TP]]
    这里我们按照这个标准结构进行排列。
    """
    
    # 构建 2x2 矩阵
    # 类别 0 = Benign (正常), 类别 1 = Malicious (恶意)
    cm = np.array([
        [tn, fp],
        [fn, tp]
    ])
    
    plt.figure(figsize=(8, 6))
    
    # 绘制热力图，使用蓝色系 'Blues'
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Malicious'], 
                yticklabels=['Normal', 'Malicious'],
                annot_kws={"size": 16}) # 放大数字字体
                
    plt.title('Confusion Matrix', fontsize=18, pad=15)
    plt.ylabel('True Label', fontsize=15, labelpad=10)
    plt.xlabel('Predicted Label', fontsize=15, labelpad=10)
    plt.xticks(fontsize=13)
    plt.yticks(fontsize=13)
    
    # 保存图像
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 混淆矩阵已成功保存至: {output_path}")
    print(f"矩阵分布:")
    print(f"  True Negative (正常判断为正常): {tn}")
    print(f"  False Positive (正常误报为恶意): {fp}")
    print(f"  False Negative (恶意漏报为正常): {fn}")
    print(f"  True Positive (恶意判断为恶意): {tp}")


if __name__ == "__main__":
    # ==========================================
    # 在这里自定义你的混淆矩阵数值
    # ==========================================
    
    TRUE_POSITIVE  = 1   # 实际恶意，预测恶意
    FALSE_NEGATIVE = 234    # 实际恶意，预测正常 (漏报)
    
    FALSE_POSITIVE = 24    # 实际正常，预测恶意 (误报)
    TRUE_NEGATIVE  = 14913  # 实际正常，预测正常
    
    # 自定义保存路径
    OUTPUT_FILE = os.path.join(BASE_DIR, "adversarial_learning/custom_confusion_matrix.png")
    
    # 调用绘图函数
    plot_confusion_matrix(
        tp=TRUE_POSITIVE,
        fn=FALSE_NEGATIVE,
        fp=FALSE_POSITIVE,
        tn=TRUE_NEGATIVE,
        output_path=OUTPUT_FILE
    )
