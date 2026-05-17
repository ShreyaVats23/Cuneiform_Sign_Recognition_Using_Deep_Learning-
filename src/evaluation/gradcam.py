"""
gradcam.py — Grad-CAM visualisation for the cuneiform ResNet classifier.

Usage (run from project root):
    python3 -m src.evaluation.gradcam

Produces two saved figures:
    gradcam_correct.png   — correctly classified examples
    gradcam_incorrect.png — misclassified examples
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image
from torchvision import transforms

from src.data.dataset import CuneiformDataset
from src.data.transforms import get_val_transforms
from src.models.resnet import get_resnet18

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Grad-CAM core
# ---------------------------------------------------------------------------

class GradCAM:
    """
    Grad-CAM for a ResNet model. Hooks into the final conv layer (layer4).
    """

    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None

        # Hook into the last conv block
        target_layer = model.layer4[-1]

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor, class_idx):
        """
        Returns a numpy heatmap (H x W, values in [0, 1]).
        image_tensor: (1, 3, 224, 224) on DEVICE
        class_idx:    integer class to explain
        """
        self.model.zero_grad()
        output = self.model(image_tensor)
        output[0, class_idx].backward()

        # Global average pool gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = torch.relu(cam).squeeze().cpu().numpy()

        # Normalise to [0, 1]
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_rgb(path, size=224):
    img = Image.open(path).convert("RGB").resize((size, size))
    return np.array(img)


def overlay_heatmap(rgb, cam, alpha=0.45):
    """Blend a Grad-CAM heatmap onto an RGB image."""
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (rgb.shape[1], rgb.shape[0]), Image.BILINEAR
        )
    ) / 255.0

    heatmap = plt.cm.jet(cam_resized)[:, :, :3]          # (H, W, 3)
    overlay = (1 - alpha) * rgb / 255.0 + alpha * heatmap
    return np.clip(overlay, 0, 1)


# ---------------------------------------------------------------------------
# Figure builder
# ---------------------------------------------------------------------------

def _save_panel(examples, idx_to_label, val_dataset, grad_cam, is_correct, out_path):
    """
    Build and save a single panel figure for either correct or incorrect examples.

    Parameters
    ----------
    examples    : list of (dataset_idx, true_idx, pred_idx, img_path)
    is_correct  : bool — controls colours and labels
    out_path    : file path for the saved PNG
    """
    n = len(examples)
    border_col = "#2ecc71" if is_correct else "#e74c3c"
    section_title = "Correct Predictions" if is_correct else "Incorrect Predictions"
    result_str    = "✓ Correct"            if is_correct else "✗ Wrong"

    fig = plt.figure(figsize=(4 * n, 5))
    gs  = gridspec.GridSpec(2, n, hspace=0.4, wspace=0.15)

    for col, (idx, true_idx, pred_idx, img_path) in enumerate(examples):
        image_tensor, _ = val_dataset[idx]
        inp = image_tensor.unsqueeze(0).to(DEVICE)

        # Re-run with grad enabled for Grad-CAM
        inp_grad = inp.clone().requires_grad_(True)
        cam = grad_cam.generate(inp_grad, pred_idx)

        rgb     = load_rgb(img_path)
        overlay = overlay_heatmap(rgb, cam)

        true_name = idx_to_label.get(true_idx, str(true_idx))
        pred_name = idx_to_label.get(pred_idx, str(pred_idx))

        # Original crop
        ax_orig = fig.add_subplot(gs[0, col])
        ax_orig.imshow(rgb)
        ax_orig.set_title(
            f"True: {true_name}\nPred: {pred_name}",
            fontsize=8, color=border_col, fontweight="bold",
        )
        ax_orig.axis("off")
        for spine in ax_orig.spines.values():
            spine.set_edgecolor(border_col)
            spine.set_linewidth(2)

        # Grad-CAM overlay
        ax_cam = fig.add_subplot(gs[1, col])
        ax_cam.imshow(overlay)
        ax_cam.set_title(result_str, fontsize=8, color=border_col)
        ax_cam.axis("off")

    fig.suptitle(
        f"Grad-CAM Visual Explanations — {section_title}",
        fontsize=13, fontweight="bold", y=1.04,
        color=border_col,
    )

    plt.savefig(out_path, bbox_inches="tight", dpi=130)
    print(f"Saved: {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_gradcam_figure(
    n_correct=4,
    n_incorrect=4,
    out_correct="gradcam_correct.png",
    out_incorrect="gradcam_incorrect.png",
):
    """
    Pick n_correct correctly classified and n_incorrect misclassified examples
    from the val set, generate Grad-CAM heatmaps, and save two separate figures.
    """
    # --- dataset & model ---
    train_probe  = CuneiformDataset("data/interim/train_grouped.csv", transform=None)
    label_to_idx = train_probe.label_to_idx
    idx_to_label = {v: k for k, v in label_to_idx.items()}

    val_dataset = CuneiformDataset(
        "data/interim/val_grouped.csv",
        transform=get_val_transforms(),
        label_to_idx=label_to_idx,
    )

    model = get_resnet18(num_classes=len(label_to_idx))
    model.load_state_dict(torch.load("models/resnet18_best.pth", map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    grad_cam = GradCAM(model)

    # --- collect examples ---
    correct_examples   = []
    incorrect_examples = []

    for idx in range(len(val_dataset)):
        if len(correct_examples) >= n_correct and len(incorrect_examples) >= n_incorrect:
            break

        image_tensor, label_idx = val_dataset[idx]
        row = val_dataset.df.iloc[idx]

        inp = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits   = model(inp)
            pred_idx = logits.argmax(dim=1).item()

        is_correct = (pred_idx == label_idx)

        if is_correct and len(correct_examples) < n_correct:
            correct_examples.append((idx, label_idx, pred_idx, row["image_path"]))
        elif not is_correct and len(incorrect_examples) < n_incorrect:
            incorrect_examples.append((idx, label_idx, pred_idx, row["image_path"]))

    # --- save two separate figures ---
    _save_panel(
        correct_examples, idx_to_label, val_dataset, grad_cam,
        is_correct=True, out_path=out_correct,
    )
    _save_panel(
        incorrect_examples, idx_to_label, val_dataset, grad_cam,
        is_correct=False, out_path=out_incorrect,
    )


if __name__ == "__main__":
    generate_gradcam_figure(
        n_correct=4,
        n_incorrect=4,
        out_correct="gradcam_correct.png",
        out_incorrect="gradcam_incorrect.png",
    )