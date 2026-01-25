import os
import yaml
import glob
import cv2
import time
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from ultralytics import YOLO
from roboflow import Roboflow
from dotenv import load_dotenv

# Wczytanie zmiennych z pliku .env
load_dotenv()

# ==========================================
# KONFIGURACJA
# ==========================================
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")
WORKSPACE_NAME = "osabosa"
PROJECT_NAME = "pcb-wovpl-9bu9t"
VERSION_NUMBER = 1

EPOCHS = 15
BATCH_SIZE = 8
DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

if not ROBOFLOW_API_KEY:
    raise ValueError("Brak klucza API. Upewnij się, że plik .env istnieje i zawiera ROBOFLOW_API_KEY.")

print(f"🖥️  Używane urządzenie: {DEVICE}")

# ==========================================
# NARZĘDZIA
# ==========================================

def yolo_to_pascal_voc(x_center, y_center, w, h, img_w, img_h):
    w_pixel = w * img_w
    h_pixel = h * img_h
    x_center_pixel = x_center * img_w
    y_center_pixel = y_center * img_h
    
    x_min = x_center_pixel - (w_pixel / 2)
    y_min = y_center_pixel - (h_pixel / 2)
    x_max = x_center_pixel + (w_pixel / 2)
    y_max = y_center_pixel + (h_pixel / 2)
    
    return [x_min, y_min, x_max, y_max]

class PCBDataset(Dataset):
    def __init__(self, img_dir, label_dir, transforms=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = transforms
        self.imgs = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.imgs[idx])
        label_path = os.path.join(self.label_dir, self.imgs[idx].replace('.jpg', '.txt'))
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_h, img_w, _ = img.shape
        img_tensor = F.to_tensor(img)

        boxes = []
        labels = []

        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    class_id, xc, yc, w, h = map(float, line.strip().split())
                    pascal_box = yolo_to_pascal_voc(xc, yc, w, h, img_w, img_h)
                    boxes.append(pascal_box)
                    labels.append(int(class_id) + 1)

        if len(boxes) > 0:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["image_id"] = torch.tensor([idx])

        return img_tensor, target

    def __len__(self):
        return len(self.imgs)

def collate_fn(batch):
    return tuple(zip(*batch))

# ==========================================
# 1. YOLOv8 (One-Stage)
# ==========================================
def train_yolo(yaml_path):
    print("\n📦 [1/2] Trening YOLOv8...")
    start_time = time.time()
    
    model = YOLO('yolov8n.pt') 
    results = model.train(
        data=yaml_path,
        epochs=EPOCHS,
        imgsz=640,
        batch=BATCH_SIZE,
        device=0 if torch.cuda.is_available() else 'cpu',
        name='yolo_experiment',
        exist_ok=True,
        verbose=False
    )
    
    train_time = time.time() - start_time
    
    val_metrics = model.val()
    inference_time_ms = val_metrics.speed['inference']
    map50 = val_metrics.box.map50
    
    return {
        "model": "YOLOv8n (One-Stage)",
        "train_time_sec": train_time,
        "inference_time_ms": inference_time_ms,
        "mAP@50": map50,
        "params": 3.2e6
    }, model

# ==========================================
# 2. Faster R-CNN (Two-Stage)
# ==========================================
def train_faster_rcnn(dataset_dir, num_classes):
    print("\n📦 [2/2] Trening Faster R-CNN...")
    
    train_dataset = PCBDataset(
        os.path.join(dataset_dir, "train/images"),
        os.path.join(dataset_dir, "train/labels")
    )
    val_dataset = PCBDataset(
        os.path.join(dataset_dir, "valid/images"),
        os.path.join(dataset_dir, "valid/labels")
    )

    data_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    
    model.to(DEVICE)
    
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    start_time = time.time()
    loss_history = []

    model.train()
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for images, targets in data_loader:
            images = list(image.to(DEVICE) for image in images)
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
        
        avg_loss = epoch_loss / len(data_loader)
        loss_history.append(avg_loss)
        print(f"  -> Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    train_time = time.time() - start_time

    model.eval()
    infer_times = []
    with torch.no_grad():
        for i in range(50):
            if i >= len(val_dataset): break
            img, _ = val_dataset[i]
            t_start = time.time()
            predictions = model([img.to(DEVICE)])
            t_end = time.time()
            infer_times.append((t_end - t_start) * 1000)
    
    avg_infer_ms = np.mean(infer_times)
    
    torch.save(model.state_dict(), "faster_rcnn_pcb.pth")
    
    plt.figure()
    plt.plot(loss_history)
    plt.title("Faster R-CNN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.savefig("faster_rcnn_loss.png")
    
    return {
        "model": "Faster R-CNN (Two-Stage)",
        "train_time_sec": train_time,
        "inference_time_ms": avg_infer_ms,
        "mAP@50": "N/A (Loss analysis)",
        "params": 41.5e6
    }, model

# ==========================================
# MAIN
# ==========================================
def main():
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE_NAME).project(PROJECT_NAME)
    version = project.version(VERSION_NUMBER)
    dataset = version.download("yolov8")
    dataset_dir = dataset.location

    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    num_classes = data_config['nc']

    data_config['path'] = dataset_dir
    data_config['train'] = "train/images"
    data_config['val'] = "valid/images"
    data_config['test'] = "test/images"
    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f)

    results = []
    
    # Badanie YOLO
    res_yolo, model_yolo = train_yolo(yaml_path)
    results.append(res_yolo)
    
    # Badanie Faster R-CNN
    res_rcnn, model_rcnn = train_faster_rcnn(dataset_dir, num_classes)
    results.append(res_rcnn)

    # Zapis wyników
    df = pd.DataFrame(results)
    print("\n📊 WYNIKI BADAŃ:")
    print(df)
    df.to_csv("research_comparison.csv", index=False)

    # Porównanie wizualne
    print("\n📸 Generowanie wizualnego porównania...")
    test_images = glob.glob(os.path.join(dataset_dir, "test/images/*.jpg"))
    if not test_images:
        test_images = glob.glob(os.path.join(dataset_dir, "valid/images/*.jpg"))
        
    test_img_path = test_images[0]
    img_raw = cv2.imread(test_img_path)
    
    # YOLO Inference
    res = model_yolo.predict(test_img_path)[0]
    img_yolo = res.plot()
    
    # Faster R-CNN Inference
    img_tensor = F.to_tensor(cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)).to(DEVICE)
    model_rcnn.eval()
    with torch.no_grad():
        pred = model_rcnn([img_tensor])[0]
    
    img_rcnn = img_raw.copy()
    for box, score in zip(pred['boxes'], pred['scores']):
        if score > 0.5:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img_rcnn, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_rcnn, f"{score:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    combined = np.hstack((img_yolo, img_rcnn))
    cv2.imwrite("comparison_visual.jpg", combined)
    print("✅ Zapisano 'comparison_visual.jpg'")

if __name__ == '__main__':
    main()