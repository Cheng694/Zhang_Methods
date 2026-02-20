from Mobile_Former import StudentNet
import torch.optim as optim
import torch.nn as nn
from tools.function import *
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
from torchvision import transforms

# --- 超参数设置 ---
num_epochs = 150
lr = 0.001
num_classes = 5
batch_size = 64
num_workers = 4

root_dir = "/data/chensw11/cheng694/Methods/NoiseData/ShipsEar_622_SNR-5"

now = datetime.now()
timestamp = now.strftime("%Y_%m_%d_%H_%M")
save_path_base = f"./model_results_SNR5/Mobile_Former_ShipsEar_{timestamp}"
path_best_acc = f"{save_path_base}_best_acc.pth"

def main():
    set_seed(42)
    best_acc = 0.0
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose([
        transforms.Resize((224, 224)), # 强制统一尺寸
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 1. 加载数据集 (直接加载训练、验证和测试集)
    train_dataset = load_data_from_ShipsEar(
    root_dir=root_dir,
    split='train',
    transform=data_transform
    )

    val_dataset = load_data_from_ShipsEar(
        root_dir=root_dir,
        split='validation',
        transform=data_transform
    )

    test_dataset = load_data_from_ShipsEar(
        root_dir=root_dir,
        split='test',
        transform=data_transform
    )


    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")

    # 2. 初始化模型与优化器
    student_model = StudentNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(student_model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

    # 3. 训练循环
    for epoch in range(num_epochs):
        student_model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        running_loss = 0.0
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = student_model(inputs)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()

        # 4. 验证阶段
        val_loss, val_acc, val_f1, val_auc, val_prec = evaluate_model(
            student_model, val_loader, device, num_classes, criterion
        )

        print(f"--- Epoch {epoch+1} Result ---")
        print(f"Val Loss: {val_loss:.4f}, ACC: {val_acc:.4f}, Precision: {val_prec:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(student_model.state_dict(), path_best_acc)
            print(f"[*] New Best ACC: {val_acc:.4f} (Saved)")
# 5. 最终测试阶段
    print("\n--- ShipsEar训练完成，开始最终测试SNR5---")
    if os.path.exists(path_best_acc):
        student_model.load_state_dict(torch.load(path_best_acc))
        t_loss, t_acc, t_f1, t_auc, t_prec = evaluate_model(
            student_model, test_loader, device, num_classes, criterion
        )
        print(f"\n[Final Test Result] -> Loss: {t_loss:.4f}, ACC: {t_acc:.4f}, Precision: {t_prec:.4f}, F1: {t_f1:.4f}, AUC: {t_auc:.4f}")

        # 权重重新命名：加上测试后的acc得分
        acc_str = f"{int(t_acc * 10000):04d}" # 将 0.9456 转换为 9456
        final_save_name = f"{save_path_base}_acc{acc_str}.pth"
        os.rename(path_best_acc, final_save_name)
        print(f"[*] Model renamed to: {final_save_name}")
    else:
        print("Best ACC model file not found, skip testing.")

if __name__ == "__main__":
    import os  # 确保导入 os 用于更名
    main()