import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from model import SwinTinyT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

model = SwinTinyT(num_classes=2)

model.load_state_dict(
    torch.load("swin_transformer_Leukemia.pth", map_location=DEVICE)
)

model.to(DEVICE)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

features = {}

def save_feature(name):
    def hook(module, input, output):
        features[name] = output.detach()
    return hook

model.norm.register_forward_hook(
    save_feature("feat")
)

def extract_feature(img_tensor):
    features.clear()

    with torch.no_grad():
        _ = model(img_tensor)

    feat = features["feat"]

    if feat.dim() == 3:
        feat = feat.mean(dim=1)

    feat = feat.squeeze().cpu().numpy()

    return feat

ref_dir = "Data Tes"

reference_features = []

for class_folder in os.listdir(ref_dir):

    class_path = os.path.join(ref_dir, class_folder)

    if not os.path.isdir(class_path):
        continue

    for file in os.listdir(class_path):

        if file.lower().endswith((".jpg", ".jpeg", ".png")):

            img_path = os.path.join(class_path, file)

            image = Image.open(img_path).convert("RGB")

            img_tensor = transform(image).unsqueeze(0).to(DEVICE)

            feat = extract_feature(img_tensor)

            reference_features.append(feat)

reference_features = np.array(reference_features)

mean_feat = np.mean(reference_features, axis=0)

cov = np.cov(reference_features, rowvar=False)

cov += np.eye(cov.shape[0]) * 1e-6

cov_inv = np.linalg.pinv(cov)

np.save("mean_feat.npy", mean_feat)
np.save("cov_inv.npy", cov_inv)

print("Reference feature berhasil disimpan")