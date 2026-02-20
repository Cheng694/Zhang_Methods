import torch
import sys
from tqdm import tqdm
from tools.dataset import MelDataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score  # 引入评估指标\
import numpy as np
from sklearn.model_selection import train_test_split
import pandas as pd
import math
import random
import os



def evaluate_model(model, data_loader, device, num_classes, criterion):
    """评估模型并返回损失、ACC、F1、AUC 和 Precision"""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_predictions = []
    all_probs = []

    # 验证阶段使用 tqdm
    val_loop = tqdm(data_loader,
                    desc="Validation",
                    leave=False,
                    file=sys.stdout)

    with torch.no_grad():
        for inputs, labels in val_loop:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)

            _, predicted = torch.max(outputs.data, 1)
            probs = torch.softmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            # 实时更新验证损失
            val_loop.set_postfix(v_loss=f"{loss.item():.4f}")

    total_samples = len(data_loader.dataset)
    epoch_loss = running_loss / total_samples
    
    # 计算各项指标
    acc = accuracy_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions, average='weighted', zero_division=0)
    # 添加 Precision 计算
    precision = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
    
    try:
        auc = roc_auc_score(
            all_labels,
            np.array(all_probs),
            multi_class='ovr',
            average='weighted'
        )
    except ValueError as e:
        print(f"\n[AUC Error]: {e}")
        print(f"Unique labels in this set: {np.unique(all_labels)}")
        auc = 0.0
        
    return epoch_loss, acc, f1, auc, precision

# --- 加载预训练权重示例 ---
def load_teacher_weights(model, path_to_pth):
    try:
        state_dict = torch.load(path_to_pth)
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = "resnet." + k  # 确保这对应你模型中定义的 teacher.resnet
            new_state_dict[new_key] = v

        # 不要移除 fc 键，直接加载
        model.load_state_dict(new_state_dict, strict=False)

        # 冻结教师（包括他的头），不让其更新
        for param in model.parameters():
            param.requires_grad = False
        model.eval()
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        
def load_data_from_csv(csv_path, transform=None):
    df = pd.read_csv(csv_path)
    file_paths = []
    labels = []

    # 打印一下列名，方便调试（可选）
    # print(f"加载 CSV: {csv_path}, 列名有: {df.columns.tolist()}")

    for idx, row in df.iterrows():
        try:
            # 1. 尝试动态匹配列名（兼容新旧 CSV）
            # 如果有 'Path' 列就用 'Path'，否则尝试原来的第一列
            path_col = 'Path' if 'Path' in df.columns else df.columns[0]
            label_col = 'Label' if 'Label' in df.columns else df.columns[-1] # Label 通常在最后

            rel_path = str(row[path_col])
            clean_rel_path = rel_path.lstrip('./')
            
            label = int(row[label_col])
            
            file_paths.append(clean_rel_path)
            labels.append(label)
        except Exception as e:
            print(f"跳过第 {idx} 行数据，错误原因: {e}")
            continue

    return MelDataset(file_paths, labels, transform=transform)
    


def adjust_distill(epoch, total_epochs=50, target_alpha=1.0):
    # 随着 epoch 增加，alpha 从 target_alpha 线性或余弦降至 min_alpha
    progress = epoch / total_epochs
    min_alpha = 0.1
    # 余弦下降公式
    alpha = min_alpha + (target_alpha - min_alpha) * (
        0.5 * (1.0 + math.cos(math.pi * progress))
    )
    return alpha

# ### 修改点4：显存安全版集成函数
def ensemble_evaluate(model_paths, test_loader, device, num_classes, StudentModelClass):
    all_labels = []
    # 在 CPU 上存储概率累加值
    summed_probs = None 

    for path in model_paths:
        model = StudentModelClass(num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        
        current_fold_probs = []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(device)
                logits, _ = model(inputs)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                current_fold_probs.append(probs)
                if summed_probs is None: # 只在第一轮记录标签
                    all_labels.extend(labels.numpy())

        # 将当前折的概率合并
        current_fold_probs = np.concatenate(current_fold_probs, axis=0)
        if summed_probs is None:
            summed_probs = current_fold_probs
        else:
            summed_probs += current_fold_probs
        
        # 关键：跑完一折删一折
        del model
        torch.cuda.empty_cache()

    avg_probs = summed_probs / len(model_paths)
    all_preds = np.argmax(avg_probs, axis=1)
    all_labels = np.array(all_labels)

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    auc = roc_auc_score(all_labels, avg_probs, multi_class='ovr')
    return acc, f1, auc


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True # 确保确定性

def load_data_from_DeepShip(root_dir, split='train', transform=None):
    """
    root_dir: DeepShips_622_snr 根目录
    split: 'train' | 'validation' | 'test'
    """
    split_dir = os.path.join(root_dir, split, 'mel')  # ⭐ 关键改动：加一层 mel

    class_to_label = {
        'cargo': 0,
        'passengership': 1,
        'tanker': 2,
        'tug': 3
    }

    file_paths = []
    labels = []

    for class_name, label in class_to_label.items():
        class_dir = os.path.join(split_dir, class_name)

        if not os.path.isdir(class_dir):
            print(f"⚠️ 警告：目录不存在 {class_dir}")
            continue

        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                full_path = os.path.join(class_dir, fname)

                # 保持你原来的相对路径逻辑
                file_paths.append(full_path)
                labels.append(label)

    return MelDataset(file_paths, labels, transform=transform)


def load_data_from_ShipsEar(root_dir, split='train', transform=None):
    """
    root_dir: ShipsEar_622_snr 根目录
    split: 'train' | 'validation' | 'test'
    """
    split_dir = os.path.join(root_dir, split, 'mel')

    class_to_label = {
        'A': 0,
        'B': 1,
        'C': 2,
        'D': 3,
        'E': 4
    }

    file_paths = []
    labels = []

    for class_name, label in class_to_label.items():
        class_dir = os.path.join(split_dir, class_name)

        if not os.path.isdir(class_dir):
            print(f"⚠️ 警告：目录不存在 {class_dir}")
            continue

        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
                full_path = os.path.join(class_dir, fname)

                file_paths.append(full_path)
                labels.append(label)

    return MelDataset(file_paths, labels, transform=transform)