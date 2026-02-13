# cam_final_fixed.py
import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from models.yolo import Model
from utils.general import non_max_suppression
from utils.torch_utils import select_device

# ---------------- Grad-CAM helper (robust) ----------------
class GradCAM:
    def __init__(self, target_module):
        """
        target_module: a nn.Module object to hook (not a name)
        """
        self.target_module = target_module
        self.activations = None    # tensor [N,C,H,W]
        self.gradients = None      # tensor [N,C,H,W] (captured via register_hook on output tensor)
        self.fwd_handle = self.target_module.register_forward_hook(self._forward_hook)
        # no backward hook on module (deprecated). we register on tensor in forward hook.

    def _forward_hook(self, module, inp, out):
        # out may be tensor or tuple/list
        out_tensor = out[0] if isinstance(out, (tuple, list)) else out
        # store activations (keep graph) and a detached copy for safe viz if needed
        self.activations = out_tensor  # keep with graph for compatibility
        self.activations_detached = out_tensor.detach().cpu()

        # register hook on output tensor to capture gradient during backward
        def _save_grad(grad):
            # grad shape [N,C,H,W]
            self.gradients = grad.detach()
        # register tensor hook (works reliably)
        try:
            out_tensor.register_hook(_save_grad)
        except Exception as e:
            print("Warning: failed to register hook on output tensor:", e)

    def compute_cam(self):
        """
        Compute Grad-CAM:
          weights = mean_pool(gradients, dim=(2,3)) -> [N,C,1,1]
          cam = relu(sum(weights * activations, dim=1)) -> [N,H,W]
        Returns numpy array list of cams (per batch item).
        """
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Activations or gradients not captured. Ensure forward then backward were called.")

        acts = self.activations      # [N,C,H,W]
        grads = self.gradients       # [N,C,H,W]

        # safe check dims
        if acts.dim() != 4 or grads.dim() != 4:
            raise RuntimeError(f"Unexpected activations/grads dims: acts {acts.shape}, grads {grads.shape}")

        # compute channel-wise weights by spatial average of gradients
        weights = torch.mean(grads, dim=(2, 3), keepdim=True)  # [N,C,1,1]

        # weighted sum of activations
        cam = torch.sum(weights * acts, dim=1)  # [N,H,W]
        cam = torch.relu(cam)

        # normalize each sample separately
        cams = []
        cam_np = cam.detach().cpu().numpy()  # [N,H,W]
        for i in range(cam_np.shape[0]):
            c = cam_np[i]
            c = c - c.min()
            if c.max() > 0:
                c = c / (c.max() + 1e-8)
            cams.append(c.astype(np.float32))
        return cams

    def release(self):
        try:
            self.fwd_handle.remove()
        except Exception:
            pass


# ---------------- helper: disable inplace flags (best-effort) ----------------
def disable_inplace(module):
    changed = []
    for m in module.modules():
        if hasattr(m, 'inplace'):
            try:
                if getattr(m, 'inplace') is True:
                    setattr(m, 'inplace', False)
                    changed.append(type(m).__name__)
            except Exception:
                pass
    return changed


# ---------------- main ----------------
if __name__ == "__main__":
    # optional: enable anomaly detection while debugging (slower, but gives stack on inplace errors)
    # torch.autograd.set_detect_anomaly(True)

    DEVICE = select_device("")  # auto
    MODEL_YAML = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/models/yolov5s.yaml"
    WEIGHT_PATH = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/runs/train/exp305/weights/best.pt"
    IMG_PATH = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/10006.jpg"

    # load model
    model = Model(MODEL_YAML, ch=3, nc=6).to(DEVICE)

    ckpt = torch.load(WEIGHT_PATH, map_location=DEVICE)
    print("checkpoint keys:", ckpt.keys())
    mobj = ckpt.get('model', ckpt)
    print("type ckpt['model']:", type(mobj))

    # robust load
    if isinstance(mobj, dict):
        model.load_state_dict(mobj)
    else:
        # if it's a Model object
        if hasattr(mobj, 'state_dict'):
            try:
                model.load_state_dict(mobj.state_dict())
            except Exception as e:
                print("Warning partial load:", e)
                sd = mobj.state_dict()
                model.load_state_dict({k: v for k, v in sd.items() if k in model.state_dict()}, strict=False)
        else:
            raise RuntimeError("Unrecognized checkpoint['model'] type")

    model.eval()

    # try to disable inplace flags everywhere
    changed = disable_inplace(model)
    print("Disabled inplace on module types:", changed)

    # print candidate modules (helps pick correct layer name)
    candidates = []
    print("\nCandidate modules containing 'c3'/'simam'/'edc':")
    for name, m in model.named_modules():
        low = name.lower()
        if 'c3' in low or 'simam' in low or 'edc' in low:
            candidates.append(name)
            print(name, type(m))
    if not candidates:
        print("  (no matching candidate names found - you may need to inspect model.named_modules() manually)")
    print("---- end list ----\n")

    # choose target layer name (must exist in dict(model.named_modules()))
    TARGET_LAYER = "model.17"  # adjust if necessary based on printed names
    modules_map = dict(model.named_modules())
    if TARGET_LAYER not in modules_map:
        raise KeyError(f"Target layer '{TARGET_LAYER}' not found. Available candidates: {candidates}")

    target_module = modules_map[TARGET_LAYER]
    cam_tool = GradCAM(target_module)

    # load image
    if not os.path.exists(IMG_PATH):
        raise FileNotFoundError(f"Image not found: {IMG_PATH}")
    orig = cv2.imread(IMG_PATH)
    if orig is None:
        raise RuntimeError(f"cv2.imread returned None for {IMG_PATH}")

    img = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    input_size = 1280
    img_resized = cv2.resize(img, (input_size, input_size)).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    img_tensor.requires_grad = True

    model.zero_grad()

    # forward: obtain raw preds (no NMS)
    outputs = model(img_tensor)
    raw_preds = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

    # apply NMS only on detached preds for visualization (not used for backward)
    det = non_max_suppression(raw_preds.detach(), 0.25, 0.45)[0]
    print("Detections after NMS:", 0 if det is None else len(det))

    # choose a scalar in raw_preds for backward: objectness column (index 4)
    if raw_preds.dim() == 3:
        obj_map = raw_preds[0, :, 4]
        max_idx = int(torch.argmax(obj_map).item())
        target_scalar = raw_preds[0, max_idx, 4]
        print("Using raw_preds objectness at index", max_idx)
    else:
        target_scalar = raw_preds.view(-1).max()
        print("Using fallback scalar")

    # backward to populate gradient hook
    model.zero_grad()
    target_scalar.backward(retain_graph=True)

    # compute CAMs (list of HxW float arrays, normalized 0-1)
    cams = cam_tool.compute_cam()  # returns list of numpy arrays

    cam_tool.release()

    # visualize first sample
    cam_map = cams[0]  # H x W, float in [0,1]
    # ensure 2D
    cam_map = np.squeeze(cam_map)
    if cam_map.ndim != 2:
        # if multi-channel, take first
        cam_map = cam_map[..., 0]

    # normalize and convert to uint8 single channel
    cam_norm = cam_map - cam_map.min()
    cam_norm = cam_norm / (cam_norm.max() + 1e-8)
    cam_uint8 = (cam_norm * 255).astype(np.uint8)  # single channel H x W, dtype=uint8

    # apply colormap (expects single-channel uint8)
    cam_color = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)  # returns BGR image

    # resize cam to original image size and overlay
    cam_color = cv2.resize(cam_color, (orig.shape[1], orig.shape[0]))
    overlay = cv2.addWeighted(orig, 0.5, cam_color, 0.5, 0)

    # plotting
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.subplot(1, 2, 2)
    plt.title(f"Grad-CAM ({TARGET_LAYER})")
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    cv2.imwrite("gradcam_edmac3_17.png", overlay)
    print("Saved gradcam_overlay.png")
