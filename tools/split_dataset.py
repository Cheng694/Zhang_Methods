from models import TeacherResNet18, StudentCNN
from moudles import *
import torch.optim as optim
import torch.nn as nn
from function import *
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
import gc


num_epochs = 30        #训练epoch
lr = 0.001             #学习率
num_classes = 4        #分类类别
k_folds = 5
batch_size = 32
num_workers = 4
w_acc = 0.4
w_f1 = 0.4
w_auc = 0.2
#加载教师模型预训练权重
teacher_weight_path = './teacher_result/DeepShip_teacher_2025_12_29_14_06_best.pth'
# --- 路径和数据加载 ---
train_csv = "train_DeepShip.csv"
test_csv = "test_DeepShip.csv"

now = datetime.now()
timestamp = now.strftime("%Y_%m_%d_%H_%M")
base_path = f"./DeepShip_CustKD/DeepShip_CustomKD_{timestamp}"

def main():
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    #加载训练集，验证集， 测试集
    full_dataset = load_data_from_csv(train_csv, is_train=True)
    test_dataset = load_data_from_csv(test_csv, is_train=False)
    print(f"Train size: {len(full_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    best_model_paths = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
        print(f"\n{'='*20} FOLD {fold + 1}/{k_folds} {'='*20}")
            # 初始化最高分记录
        best_total_score = 0.0
        path_best_weighted = f"{base_path}_fold{fold+1}_best.pth"
        best_model_paths.append(path_best_weighted)

        train_sub = Subset(full_dataset, train_idx)
        val_sub = Subset(full_dataset, val_idx)
        train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        teacher_model = TeacherResNet18(num_classes=num_classes).to(device)
        student_model = StudentCNN(num_classes=num_classes).to(device)
        CustomKD_criterion = CustomKD(t_dim=512, s_dim=256, temp=1.0).to(device)

        #加载教师预训练权重，冻结权重
        load_teacher_weights(teacher_model, teacher_weight_path)
        print("\n--- 冻结验证 ---")
        first_param_name = next(iter(teacher_model.named_parameters()))[0]
        first_param = next(iter(teacher_model.parameters()))
        print(f"教师模型第一个参数 '{first_param_name}' 的 requires_grad: {first_param.requires_grad}")
        teacher_model.eval()

        criterion = nn.CrossEntropyLoss()  # 损失函数定义
        opt_tea = optim.AdamW(CustomKD_criterion.t_projector.parameters(), lr=lr)
        opt_stu = optim.AdamW(list(student_model.parameters()) + 
                              list(CustomKD_criterion.s_projector.parameters()), lr=lr)
        scheduler_tea = CosineAnnealingLR(opt_tea, T_max=num_epochs)
        scheduler_stu = CosineAnnealingLR(opt_stu, T_max=num_epochs)
        for epoch in range(num_epochs):
            CustomKD_criterion.train()
            student_model.eval()
            pbar1 = tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch+1} [S1]")
            for inputs, labels in pbar1:
                inputs = inputs.to(device)
                labels = labels.to(device)
                with torch.no_grad():
                    T_logits, T_feats = teacher_model(inputs)
                
                loss_cust = CustomKD_criterion(
                    stage='customization', 
                    T_feats=T_feats, 
                    student_fc=student_model.fc, 
                    target=labels)
                opt_tea.zero_grad()
                loss_cust.backward()
                opt_tea.step()
                pbar1.set_postfix(loss_cust=f"{loss_cust.item():.4f}")
            scheduler_tea.step()
            student_model.train()
            CustomKD_criterion.eval()  # 学生模型在蒸馏阶段不更新参数
            pbar2 = tqdm(train_loader, desc=f"Fold {fold+1} Ep {epoch+1} [S2]")
            for inputs, labels in pbar2:
                inputs = inputs.to(device)
                labels = labels.to(device)
                with torch.no_grad():
                    T_logits, T_feats = teacher_model(inputs)
                
                S_logits, S_feats = student_model(inputs)
                loss_spec, loss_gen, loss_logit = CustomKD_criterion(
                    stage='distillation',
                    T_feats=T_feats,
                    S_feats=S_feats,
                    T_logits=T_logits,
                    S_logits=S_logits
                )
                # 总损失
                ce_loss = criterion(S_logits, labels)
                
                loss = ce_loss + loss_spec + loss_gen + loss_logit

                opt_stu.zero_grad()
                loss.backward()
                opt_stu.step()
                pbar2.set_postfix(
                    ce_loss=f"{ce_loss.item():.4f}",
                    loss_spec=f"{loss_spec.item():.4f}",
                    loss_gen=f"{loss_gen.item():.4f}",
                    loss_logit=f"{loss_logit.item():.4f}"
                )
            scheduler_stu.step()
            # --- 验证阶段 ---
            val_loss, val_acc, val_f1, val_auc = evaluate_model(
                student_model, val_loader, device, num_classes, criterion  # 传入 criterion
            )
            print(f"Epoch [{epoch + 1}/{num_epochs}], "
                f"Val ACC: {val_acc:.4f}, "
                f"Val F1: {val_f1:.4f}, "
                f"Val AUC: {val_auc:.4f}")
            # 分别判断并保存
            current_score = (w_acc * val_acc) + (w_f1 * val_f1) + (w_auc * val_auc)
            # 3. 根据综合得分保存模型
            if current_score > best_total_score:
                best_total_score = current_score
                torch.save(student_model.state_dict(), path_best_weighted)
                print(f"[*] New Best Weighted Score: {current_score:.4f} (Saved)")
                print(f"    (ACC: {val_acc:.4f}, F1: {val_f1:.4f}, AUC: {val_auc:.4f})")
        del teacher_model, student_model, CustomKD_criterion, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # --- 最终集成测试阶段 ---
    print("\n" + "="*30)
    print("开始 K-Fold 集成验证 (Averaging Ensemble)")
    print("="*30)
    if len(best_model_paths) > 0:
        # 注意：这里调用的是优化过的函数
        e_acc, e_f1, e_auc = ensemble_evaluate(
            best_model_paths, test_loader, device, num_classes, StudentCNN
        )
        print(f"\n[Ensemble Result] -> ACC: {e_acc:.4f}, F1: {e_f1:.4f}, AUC: {e_auc:.4f}")

if __name__ == "__main__":
    main()











