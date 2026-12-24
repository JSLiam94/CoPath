import os
import sys
import json
import pickle
import random
from .metrics import get_eval_metrics,print_metrics
from sklearn.metrics import confusion_matrix
import torch
from tqdm import tqdm
from torch.amp import autocast, GradScaler
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import numpy as np

def read_split_data(root: str):
    assert os.path.exists(root), "dataset root: {} does not exist.".format(root)

    # 定义训练集和验证集的路径
    train_root = os.path.join(root, "train")
    val_root = os.path.join(root, "val")
    if os.path.islink(val_root):
        raise ValueError("Use an independent val directory.")

    # 检查 train 和 val 文件夹是否存在
    assert os.path.exists(train_root), "train folder does not exist in {}".format(root)
    assert os.path.exists(val_root), "val folder does not exist in {}".format(root)

    # 遍历 train 文件夹，一个文件夹对应一个类别
    flower_class = [cla for cla in os.listdir(train_root) if os.path.isdir(os.path.join(train_root, cla))]
    # 排序，保证各平台顺序一致
    flower_class.sort()
    # 生成类别名称以及对应的数字索引
    class_indices = dict((k, v) for v, k in enumerate(flower_class))
    json_str = json.dumps(dict((val, key) for key, val in class_indices.items()), indent=4)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    train_images_path = []  # 存储训练集的所有图片路径
    train_images_label = []  # 存储训练集图片对应索引信息
    val_images_path = []  # 存储验证集的所有图片路径
    val_images_label = []  # 存储验证集图片对应索引信息
    every_class_num = []  # 存储每个类别的样本总数
    supported = [".jpg", ".JPG", ".png", ".PNG"]  # 支持的文件后缀类型

    # 遍历 train 文件夹
    for cla in flower_class:
        cla_train_path = os.path.join(train_root, cla)
        cla_val_path = os.path.join(val_root, cla)

        # 获取 train 文件夹下的所有图片路径
        train_images = [os.path.join(cla_train_path, i) for i in os.listdir(cla_train_path)
                        if os.path.splitext(i)[-1] in supported]
        train_images.sort()  # 排序，保证各平台顺序一致

        # 获取 val 文件夹下的所有图片路径
        val_images = [os.path.join(cla_val_path, i) for i in os.listdir(cla_val_path)
                      if os.path.splitext(i)[-1] in supported]
        val_images.sort()  # 排序，保证各平台顺序一致

        # 获取该类别对应的索引
        image_class = class_indices[cla]

        # 记录该类别的样本数量
        every_class_num.append(len(train_images) + len(val_images))

        # 将 train 图片路径和标签加入训练集
        for img_path in train_images:
            train_images_path.append(img_path)
            train_images_label.append(image_class)

        # 将 val 图片路径和标签加入验证集
        for img_path in val_images:
            val_images_path.append(img_path)
            val_images_label.append(image_class)

    print("{} images were found in the dataset.".format(sum(every_class_num)))
    print("{} images for training.".format(len(train_images_path)))
    print("{} images for validation.".format(len(val_images_path)))
    assert len(train_images_path) > 0, "number of training images must greater than 0."
    assert len(val_images_path) > 0, "number of validation images must greater than 0."

    plot_image = False
    if plot_image:
        # 绘制每种类别个数柱状图
        plt.bar(range(len(flower_class)), every_class_num, align='center')
        # 将横坐标0,1,2,3,4替换为相应的类别名称
        plt.xticks(range(len(flower_class)), flower_class)
        # 在柱状图上添加数值标签
        for i, v in enumerate(every_class_num):
            plt.text(x=i, y=v + 5, s=str(v), ha='center')
        # 设置x坐标
        plt.xlabel('image class')
        # 设置y坐标
        plt.ylabel('number of images')
        # 设置柱状图的标题
        plt.title('flower class distribution')
        plt.show()

    return train_images_path, train_images_label, val_images_path, val_images_label

def plot_data_loader_image(data_loader):
    batch_size = data_loader.batch_size
    plot_num = min(batch_size, 4)

    json_path = './class_indices.json'
    assert os.path.exists(json_path), json_path + " does not exist."
    json_file = open(json_path, 'r')
    class_indices = json.load(json_file)

    for data in data_loader:
        images, labels = data
        for i in range(plot_num):
            # [C, H, W] -> [H, W, C]
            img = images[i].numpy().transpose(1, 2, 0)
            # 反Normalize操作
            img = (img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
            label = labels[i].item()
            plt.subplot(1, plot_num, i+1)
            plt.xlabel(class_indices[str(label)])
            plt.xticks([])  # 去掉x轴的刻度
            plt.yticks([])  # 去掉y轴的刻度
            plt.imshow(img.astype('uint8'))
        plt.show()


def write_pickle(list_info: list, file_name: str):
    with open(file_name, 'wb') as f:
        pickle.dump(list_info, f)


def read_pickle(file_name: str) -> list:
    with open(file_name, 'rb') as f:
        info_list = pickle.load(f)
        return info_list


def print_metrics_txt(metrics, file=None):
    if file is None:
        file = sys.stdout  # 默认输出到控制台
    for key, value in metrics.items():
        file.write(f"{key}: {value}\n")


def resolve_precision(device, precision="auto"):
    if device.type != "cuda":
        if precision not in ("auto", "fp32"):
            raise ValueError("Mixed precision requires CUDA.")
        return "fp32"
    if precision in ("auto", "bf16"):
        with torch.cuda.device(device):
            supported = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
        if precision == "auto":
            return "bf16" if supported else "fp16"
        if not supported:
            raise ValueError("This CUDA device does not support native BF16.")
    if precision not in ("fp16", "bf16", "fp32"):
        raise ValueError(f"Unknown precision: {precision}")
    return precision


def _forward_loss(model, images, labels, precision, epoch, step):
    device = images.device
    mixed = precision != "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    # Replay stochastic layers and update BatchNorm only once on retry.
    stats = [(b, b.clone()) for name, b in model.named_buffers()
             if name.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    if mixed:
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state(device)

    for attempt in range(2 if mixed else 1):
        with autocast(device_type=device.type, dtype=dtype, enabled=mixed and attempt == 0):
            logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits.float(), labels)
        if torch.isfinite(loss) & torch.isfinite(logits).all():
            return logits.detach().argmax(1), loss
        del logits, loss
        with torch.no_grad():
            for buf, saved in stats:
                buf.copy_(saved)
        if mixed and not attempt:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng, device)
            print(f"epoch={epoch} batch={step} nonfinite {precision}, retrying in fp32", flush=True)
    raise FloatingPointError(f"Nonfinite FP32 logits or loss at epoch={epoch} batch={step}")


def train_one_epoch(model, optimizer, data_loader, device, epoch, accumulation_steps=1,
                    precision="auto", scaler=None):
    precision = resolve_precision(device, precision)
    if scaler is None:
        scaler = GradScaler(enabled=precision == "fp16")
    model.train()
    optimizer.zero_grad()
    total_loss = correct = samples = 0
    batches = tqdm(data_loader, file=sys.stdout)
    for step, (images, labels) in enumerate(batches):
        labels = labels.to(device)
        pred, loss = _forward_loss(model, images.to(device), labels, precision, epoch, step)
        group_start = step - step % accumulation_steps
        group_size = min(accumulation_steps, len(batches) - group_start)
        scaler.scale(loss / group_size).backward()
        if step + 1 == group_start + group_size:
            if not scaler.is_enabled():
                norms = [torch.linalg.vector_norm(p.grad) for p in model.parameters()
                         if p.grad is not None]
                if not torch.isfinite(torch.stack(norms)).all():
                    optimizer.zero_grad()
                    raise FloatingPointError(f"Nonfinite gradient at epoch={epoch} batch={step}")
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        samples += labels.numel()
        correct += (pred == labels).sum().item()
        total_loss += loss.item()
        batches.desc = (f"[train epoch {epoch}] loss: {total_loss / (step + 1):.3f}, "
                        f"acc: {correct / samples:.3f}")
    return total_loss / len(batches), correct / samples


@torch.no_grad()
def evaluate(model, data_loader, device, epoch,txt):
    loss_function = torch.nn.CrossEntropyLoss()

    model.eval()
    all_preds_val = []
    all_targets_val = []
    all_probs_val = []
    accu_num = torch.zeros(1).to(device)   # 累计预测正确的样本数
    accu_loss = torch.zeros(1).to(device)  # 累计损失

    sample_num = 0
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]

        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()

        loss = loss_function(pred, labels.to(device))
        accu_loss += loss
        probs = torch.nn.functional.softmax(pred, dim=-1)
        all_probs_val.extend(probs.cpu().numpy())
        all_preds_val.extend(pred_classes.cpu().numpy())  # 将预测值添加到列表中
        all_targets_val.extend(labels.cpu().numpy())
        data_loader.desc = "[valid epoch {}] loss: {:.3f}, acc: {:.4f}".format(epoch,
                                                                               accu_loss.item() / (step + 1),
                                                                               accu_num.item() / sample_num)
    #使用metrics.py
    # 计算验证指标
    val_metrics = get_eval_metrics(all_targets_val, all_preds_val, probs_all=all_probs_val, prefix="val_")
            
    # 打印指标
    print("Validation Metrics:")
    print_metrics(val_metrics)
            
            # 打开一个文件用于写入
    with open(txt, 'a') as file:
                # 写入指标
        file.write('epoch :'+str(epoch)+'\n')        
        file.write("\nValidation Metrics:\n")
        print_metrics_txt(val_metrics, file=file)


    return accu_loss.item() / (step + 1), accu_num.item() / sample_num

@torch.no_grad()
def evaluate_confusion_matrix(model, data_loader, device, epoch, txt, split="val"):
    loss_function = torch.nn.CrossEntropyLoss()
    model.eval()
    
    # 初始化收集变量
    all_preds_val = []
    all_targets_val = []
    all_probs_val = []
    accu_num = torch.zeros(1).to(device)
    accu_loss = torch.zeros(1).to(device)
    sample_num = 0

    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]
        
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        
        loss = loss_function(pred, labels.to(device))
        accu_loss += loss
        
        probs = torch.nn.functional.softmax(pred, dim=-1)
        all_probs_val.extend(probs.cpu().numpy())
        all_preds_val.extend(pred_classes.cpu().numpy())
        all_targets_val.extend(labels.cpu().numpy())
        
        data_loader.desc = f"[{split} epoch {epoch}] loss: {accu_loss.item()/(step+1):.3f}, acc: {accu_num.item()/sample_num:.4f}"

    # 计算评估指标（包括混淆矩阵）
    cm = confusion_matrix(all_targets_val, all_preds_val)
    val_metrics = get_eval_metrics(all_targets_val, all_preds_val, probs_all=all_probs_val, prefix=f"{split}_")
    val_metrics[f'{split}_confusion_matrix'] = cm  # 将混淆矩阵加入指标字典
    # 写入文件
    with open(txt, 'a') as file:
        file.write(f'epoch: {epoch}\n')
        file.write(f"\n{split} Metrics:\n")
        print_metrics_txt(val_metrics, file=file)
        file.write("\nConfusion Matrix:\n")
        for row in cm:
            file.write(' '.join(map(str, row)) + '\n')
            
    # 打印指标
    print(f"{split} Metrics:")
    print_metrics(val_metrics)
    print("\nConfusion Matrix:")
    print(cm)

    return accu_loss.item()/(step+1), accu_num.item()/sample_num


@torch.no_grad()
def evaluate_confusion_matrix_ROC(model, data_loader, device, epoch, txt):
    loss_function = torch.nn.CrossEntropyLoss()
    model.eval()
    
    # 初始化收集变量
    all_preds_val = []
    all_targets_val = []
    all_probs_val = []
    accu_num = torch.zeros(1).to(device)
    accu_loss = torch.zeros(1).to(device)
    sample_num = 0

    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        sample_num += images.shape[0]
        
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]
        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        
        loss = loss_function(pred, labels.to(device))
        accu_loss += loss
        
        probs = torch.nn.functional.softmax(pred, dim=-1)
        all_probs_val.extend(probs.cpu().numpy())
        all_preds_val.extend(pred_classes.cpu().numpy())
        all_targets_val.extend(labels.cpu().numpy())
        
        data_loader.desc = f"[valid epoch {epoch}] loss: {accu_loss.item()/(step+1):.3f}, acc: {accu_num.item()/sample_num:.4f}"

    # 计算评估指标（包括混淆矩阵）
    cm = confusion_matrix(all_targets_val, all_preds_val)
    val_metrics = get_eval_metrics(all_targets_val, all_preds_val, probs_all=all_probs_val, prefix="val_")
    val_metrics['val_confusion_matrix'] = cm  # 将混淆矩阵加入指标字典
    # 写入文件
    with open(txt, 'a') as file:
        file.write(f'epoch: {epoch}\n')
        file.write("\nValidation Metrics:\n")
        print_metrics_txt(val_metrics, file=file)
        file.write("\nConfusion Matrix:\n")
        for row in cm:
            file.write(' '.join(map(str, row)) + '\n')
            
    # 打印指标
    print("Validation Metrics:")
    print_metrics(val_metrics)
    print("\nConfusion Matrix:")
    print(cm)

    # 绘制ROC曲线
    n_classes = len(np.unique(all_targets_val))
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(np.array(all_targets_val) == i, np.array(all_probs_val)[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # 绘制ROC曲线图
    plt.figure()
    for i in range(n_classes):
        plt.plot(fpr[i], tpr[i], label=f'ROC curve of class {i} (AUC = {roc_auc[i]:.5f})')
    
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    
    # 保存ROC曲线图
    save_path = os.path.join('./', f'roc_curve_epoch_{epoch}.png')
    plt.savefig(save_path,dpi=300)
    plt.close()
    
    return accu_loss.item()/(step+1), accu_num.item()/sample_num
