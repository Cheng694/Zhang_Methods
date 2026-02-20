from MobileViT import StudentNet
# from models import TeacherResNet18, StudentCNN # 如果不用可以注释掉
from tqdm import tqdm
import torch
import torch.nn as nn
from tools.function import * 
from torchvision import transforms
from torch.utils.data import DataLoader
from tools.function import *
# 确保导入评估函数，或者直接在此定义


num_classes = 4
# 注意：修正了路径开头的点号（原本是 .model... 可能是想写 ./model...）
path = "./model_results_clean/MobileViT_DeepShip_2026_01_29_13_48_acc9765.pth"
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# 加载模型
teacher_model = StudentNet(num_classes=num_classes).to(device)
teacher_model.load_state_dict(torch.load(path))

test_csv = "./test_DeepShip_mel.csv"
data_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

test_dataset = load_data_from_csv(test_csv, transform=data_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
criterion = nn.CrossEntropyLoss()
# 使用综合评估函数
# 注意：请确保你的 tools.function 中有这个函数，或者直接把之前定义的粘贴过来
t_loss, t_acc, t_f1, t_auc, t_prec = evaluate_model(
            teacher_model, test_loader, device, num_classes, criterion
        )
print(f"\n[Final Test Result] -> Loss: {t_loss:.4f}, ACC: {t_acc:.4f}, Precision: {t_prec:.4f}, F1: {t_f1:.4f}, AUC: {t_auc:.4f}")
