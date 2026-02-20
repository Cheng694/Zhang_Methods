import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
from tqdm import tqdm

from Efficient_Former import StudentNet

def train_model():
    # 1. 配置参数
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    num_classes = 5
    batch_size = 32
    epochs = 10
    lr = 1e-4
    data_dir = './data' # 请修改为你的数据集路径

    # 2. 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3. 加载数据集 (使用 ImageFolder)
    train_dataset = datasets.ImageFolder(root=f'{data_dir}/train', transform=transform)
    val_dataset = datasets.ImageFolder(root=f'{data_dir}/val', transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # 4. 初始化模型、损失函数和优化器
    model = StudentNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    # 5. 训练循环
    print(f"开始训练，设备: {device}")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            # EfficientFormerV2 如果开启了 distillation，会返回元组 (cls_out, dist_out)
            outputs = model(images)
            
            if isinstance(outputs, tuple):
                loss = (criterion(outputs[0], labels) + criterion(outputs[1], labels)) / 2
            else:
                loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

    # 6. 最终评估
    evaluate(model, val_loader, device, num_classes)

def evaluate(model, loader, device, num_classes):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算指标
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    # AUC 计算 (多分类需处理)
    all_labels_onehot = np.eye(num_classes)[all_labels]
    auc = roc_auc_score(all_labels_onehot, all_probs, multi_class='ovr')

    print("\n--- 评估结果 ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"AUC:      {auc:.4f}")

if __name__ == '__main__':
    train_model()