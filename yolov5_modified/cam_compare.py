import torch
import cv2
import numpy as np
from pathlib import Path
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ------------------- Paths -------------------
model_A = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/runs/train/exp481/weights/best.pt"
model_B = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/runs/train/exp300/weights/best.pt"
img_path = "/root/autodl-tmp/pcb/PCB_Error_Detect/yolov5_modified/data/10000.jpg"

save_dir = Path("cam_results")
save_dir.mkdir(parents=True, exist_ok=True)

device = "cuda:0" if torch.cuda.is_available() else "cpu"


# -------- Load YOLO model --------
def load_yolo(weights):
    ckpt = torch.load(weights, map_location=device)
    model = ckpt['model'].float()
    model.eval().to(device)
    return model


model_base = load_yolo(model_A)
model_fsf = load_yolo(model_B)


# -------- Wrapper for YOLO so CAM reads tensor output --------
class YOLOWrapper(torch.nn.Module):
    def __init__(self, yolo):
        super().__init__()
        self.yolo = yolo

    def forward(self, x):
        # run backbone + head, stop before NMS
        return self.yolo.model(x)  # returns raw feature maps (no NMS)


wrapped_base = YOLOWrapper(model_base)
wrapped_fsf = YOLOWrapper(model_fsf)

# -------- Load Image --------
img = cv2.imread(img_path)
if img is None:
    raise FileNotFoundError(f"❌ Image not found: {img_path}")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_norm = img_rgb.astype(np.float32) / 255.0

img_input = cv2.resize(img_rgb, (640, 640))
img_input = img_input.transpose(2, 0, 1)
img_input = torch.from_numpy(img_input).float().unsqueeze(0).to(device) / 255.0

# -------- Target layer --------
target_layer = model_base.model[-2]  # last conv before Detect


# -------- CAM function --------
def run_cam(model, tag):
    cam = GradCAM(model=model, target_layers=[target_layer])

    grayscale_cam = cam(
        input_tensor=img_input,
        targets=None,  # classification target None
        eigen_smooth=False
    )[0]

    vis = show_cam_on_image(img_norm, grayscale_cam, use_rgb=True)
    cv2.imwrite(str(save_dir / f"{tag}_cam.jpg"), vis)
    return grayscale_cam


cam_base = run_cam(wrapped_base, "baseline")
cam_fsf = run_cam(wrapped_fsf, "fsf")

# -------- Diff Heatmap --------
diff = np.abs(cam_fsf - cam_base)
diff = (diff / diff.max() * 255).astype(np.uint8)
diff_color = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
cv2.imwrite(str(save_dir / "diff_heatmap.jpg"), diff_color)

print(f"✅ CAM results saved in: {save_dir}")
