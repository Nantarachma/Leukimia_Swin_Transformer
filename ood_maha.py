import os
import torch
import numpy as np
from scipy.spatial.distance import mahalanobis
from torch.nn.functional import softmax

features = {}
mean_feat = None
cov_inv = None
hook_registered = False


def save_feature(name):
    def hook(module, input, output):
        features[name] = output.detach()
    return hook


def register_hook(model):
    global hook_registered

    if hook_registered:
        return

    # Gunakan layer norm akhir
    model.norm.register_forward_hook(save_feature("feat"))

    hook_registered = True


def load_ood_reference(
    mean_path="mean_feat.npy",
    cov_inv_path="cov_inv.npy"
):
    global mean_feat, cov_inv

    if not os.path.exists(mean_path):
        raise FileNotFoundError(f"File tidak ditemukan: {mean_path}")

    if not os.path.exists(cov_inv_path):
        raise FileNotFoundError(f"File tidak ditemukan: {cov_inv_path}")

    mean_feat = np.load(mean_path)
    cov_inv = np.load(cov_inv_path)

    print("OOD reference berhasil dimuat")
    print("Mean shape:", mean_feat.shape)
    print("Cov inv shape:", cov_inv.shape)


def setup_ood(model):
    register_hook(model)
    load_ood_reference()


def extract_feature(model, img_tensor):
    features.clear()

    with torch.no_grad():
        _ = model(img_tensor)

    if "feat" not in features:
        raise ValueError(
            "Feature hook gagal. Pastikan model memiliki layer model.norm."
        )

    feat = features["feat"]

    if feat.dim() == 3:
        feat = feat.mean(dim=1)

    elif feat.dim() == 4:
        feat = feat.mean(dim=[2, 3])

    feat = feat.squeeze().cpu().numpy()

    return feat


def predict_with_ood(image, model, transform, device, threshold=15.0):
    global mean_feat, cov_inv

    if mean_feat is None or cov_inv is None:
        raise ValueError(
            "OOD reference belum dimuat. Jalankan setup_ood(model) dulu."
        )

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probs = softmax(output, dim=1)

        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = torch.max(probs).item()

    feat = extract_feature(model, img_tensor)

    try:
        dist = mahalanobis(feat, mean_feat, cov_inv)

        if np.isnan(dist) or dist > 1e5:
            raise ValueError("Distance invalid")

        is_ood = dist > threshold

    except Exception:
        dist = float("nan")
        is_ood = True

    return {
        "pred_idx": pred_idx,
        "confidence": confidence,
        "probs": probs[0],
        "distance": dist,
        "is_ood": is_ood
    }