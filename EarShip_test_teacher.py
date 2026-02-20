from moudles import *
from models import *
from tqdm import tqdm
import torch
from tools.function import *
from torchvision import transforms
from torch.utils.data import DataLoader

num_classes = 5
path = "teacher_result/EarShip_teacher.pth"
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
teacher_model = TeacherResNet18(num_classes=num_classes).to(device)
teacher_model.load_state_dict(torch.load(path))
test_csv = "DataSet/test_EarShip.csv"
data_transform = transforms.Compose([
        transforms.Resize((224, 224)), # 强制统一尺寸
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
test_dataset = load_data_from_csv(test_csv, transform=data_transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
criterion = torch.nn.CrossEntropyLoss()
t_loss, t_acc, t_f1, t_auc = evaluate_model(
    teacher_model, test_loader, device, num_classes, criterion
)
print(f"Loss: {t_loss:.4f}, ACC: {t_acc:.4f}, F1: {t_f1:.4f}, AUC: {t_auc:.4f}")
