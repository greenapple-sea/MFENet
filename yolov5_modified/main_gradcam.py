# # # # # # # # # # import os
# # # # # # # # # # import random
# # # # # # # # # # import time
# # # # # # # # # # import argparse
# # # # # # # # # # import numpy as np
# # # # # # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # # # # # import cv2
# # # # # # # # # #
# # # # # # # # # # import argparse
# # # # # # # # # # import json
# # # # # # # # # # import os
# # # # # # # # # # import sys
# # # # # # # # # # from pathlib import Path
# # # # # # # # # # from threading import Thread
# # # # # # # # # #
# # # # # # # # # # import numpy as np
# # # # # # # # # # import torch
# # # # # # # # # # from tqdm import tqdm
# # # # # # # # # #
# # # # # # # # # # FILE = Path(__file__).resolve()
# # # # # # # # # # ROOT = FILE.parents[0]  # YOLOv5 root directory
# # # # # # # # # # if str(ROOT) not in sys.path:
# # # # # # # # # #     sys.path.append(str(ROOT))  # add ROOT to PATH
# # # # # # # # # # ROOT = ROOT.relative_to(Path.cwd())  # relative
# # # # # # # # # #
# # # # # # # # # # # 数据集类别名
# # # # # # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # # # # # yolov5s网络中的三个detect层
# # # # # # # # # # target_layers = ['model.17', 'model.20', 'model.23']
# # # # # # # # # #
# # # # # # # # # # # Arguments
# # # # # # # # # # parser = argparse.ArgumentParser()
# # # # # # # # # # parser.add_argument('--model-path', type=str, default=ROOT / 'runs/train/exp481/weights/best.pt', help='Path to the model')
# # # # # # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10065.jpg', help='input image path')
# # # # # # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # # # # # parser.add_argument('--img-size', type=int, default=640*2, help="input image size")
# # # # # # # # # # parser.add_argument('--target-layer', type=str, default='model_17',
# # # # # # # # # #                     help='The layer hierarchical address to which gradcam will applied,'
# # # # # # # # # #                          ' the names should be separated by underline')
# # # # # # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # # # # # #                     help='do not show label and box on the heatmap')
# # # # # # # # # # args = parser.parse_args()
# # # # # # # # # #
# # # # # # # # # #
# # # # # # # # # # # def get_res_img(bbox, mask, res_img):
# # # # # # # # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(
# # # # # # # # # # #         np.uint8)
# # # # # # # # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # # # # # # #     # n_heatmat = (Box.fill_outer_box(heatmap, bbox) / 255).astype(np.float32)
# # # # # # # # # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # # # # # # # # #     res_img = res_img / 255
# # # # # # # # # # #     res_img = cv2.add(res_img, n_heatmat)
# # # # # # # # # # #     res_img = (res_img / res_img.max())
# # # # # # # # # # #     return res_img, n_heatmat
# # # # # # # # # #
# # # # # # # # # #
# # # # # # # # # # def get_res_img(bbox, mask, res_img):
# # # # # # # # # #     # 确保 mask 是 numpy 并去除多余维度
# # # # # # # # # #     mask = mask.squeeze().cpu().numpy()  # shape: (H, W)
# # # # # # # # # #
# # # # # # # # # #     # 归一化到 [0, 1]
# # # # # # # # # #     mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
# # # # # # # # # #
# # # # # # # # # #     # 转换为 uint8
# # # # # # # # # #     mask_uint8 = np.uint8(255 * mask)
# # # # # # # # # #
# # # # # # # # # #     # 【可选】增强对比度
# # # # # # # # # #     mask_uint8 = cv2.normalize(mask_uint8, None, 0, 255, cv2.NORM_MINMAX)
# # # # # # # # # #     # mask_uint8 = np.power(mask_uint8 / 255.0, 1.5) * 255
# # # # # # # # # #     # mask_uint8 = np.uint8(np.clip(mask_uint8, 0, 255))
# # # # # # # # # #
# # # # # # # # # #     # 【可选】阈值处理，只保留强烈关注区域
# # # # # # # # # #     # _, mask_uint8 = cv2.threshold(mask_uint8, 128, 255, cv2.THRESH_BINARY)
# # # # # # # # # #
# # # # # # # # # #     # 应用 COLORMAP
# # # # # # # # # #     heatmap = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_HOT)
# # # # # # # # # #
# # # # # # # # # #     # 转换为 float32 并叠加到原图上
# # # # # # # # # #     heatmap = heatmap.astype(np.float32) / 255
# # # # # # # # # #     res_img_float = res_img.astype(np.float32) / 255
# # # # # # # # # #
# # # # # # # # # #     # 加权融合热力图和原图
# # # # # # # # # #     alpha = 0.6  # 热力图占比更高
# # # # # # # # # #     overlayed_img = cv2.addWeighted(res_img_float, 1 - alpha, heatmap, alpha, 0)
# # # # # # # # # #
# # # # # # # # # #     # 返回前转为 uint8
# # # # # # # # # #     return (overlayed_img * 255).astype(np.uint8), heatmap
# # # # # # # # # #
# # # # # # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # # # # # #     img = cv2.imread('temp.jpg')
# # # # # # # # # #
# # # # # # # # # #     # Plots one bounding box on image img
# # # # # # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # # # # # #     if label:
# # # # # # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # # # # # #                     lineType=cv2.LINE_AA)
# # # # # # # # # #     return img
# # # # # # # # # #
# # # # # # # # # #
# # # # # # # # # # def main(img_path):
# # # # # # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # # # # # #     device = args.device
# # # # # # # # # #     input_size = (args.img_size, args.img_size)
# # # # # # # # # #     img = cv2.imread(img_path)
# # # # # # # # # #     print('[INFO] Loading the model')
# # # # # # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # # # # # #     tic = time.time()
# # # # # # # # # #
# # # # # # # # # #     # 初始化一个空的综合热力图
# # # # # # # # # #     combined_mask = None
# # # # # # # # # #
# # # # # # # # # #     # 获取所有层的 masks 并叠加
# # # # # # # # # #     for target_layer in target_layers:
# # # # # # # # # #         if args.method == 'gradcam':
# # # # # # # # # #             saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # # # #         elif args.method == 'gradcampp':
# # # # # # # # # #             saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # # # #
# # # # # # # # # #         masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # # # # # # # #         result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # # # # # #         result = result[..., ::-1]
# # # # # # # # # #
# # # # # # # # # #         # 只在第一次获取原始图像和预测框信息
# # # # # # # # # #         if combined_mask is None:
# # # # # # # # # #             combined_mask = torch.zeros_like(masks[0])  # 初始化mask
# # # # # # # # # #             res_img = result.copy()
# # # # # # # # # #
# # # # # # # # # #         # 将每层的 mask 相加
# # # # # # # # # #         for mask in masks:
# # # # # # # # # #             combined_mask += mask
# # # # # # # # # #
# # # # # # # # # #     # 归一化合并后的热力图
# # # # # # # # # #     combined_mask = combined_mask / len(target_layers)
# # # # # # # # # #
# # # # # # # # # #     # 使用合并后的 mask 生成最终结果图
# # # # # # # # # #     res_img, heat_map = get_res_img(bbox=None, mask=combined_mask, res_img=res_img)
# # # # # # # # # #
# # # # # # # # # #     # 绘制所有检测框和标签
# # # # # # # # # #     for i, bbox in enumerate(boxes[0]):
# # # # # # # # # #         cls_name = class_names[0][i]
# # # # # # # # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # # # # # # # #         res_img = plot_one_box(bbox, res_img, label=label, color=colors[int(names.index(cls_name))], line_thickness=3)
# # # # # # # # # #
# # # # # # # # # #     # 保存结果
# # # # # # # # # #     imgae_name = os.path.basename(img_path)
# # # # # # # # # #     save_path = f'{args.output_dir}{imgae_name[:-4]}'
# # # # # # # # # #     if not os.path.exists(save_path):
# # # # # # # # # #         os.makedirs(save_path)
# # # # # # # # # #     output_path = f'{save_path}/combined_{args.method}.jpg'
# # # # # # # # # #     cv2.imwrite(output_path, res_img * 255)
# # # # # # # # # #     print(f'[INFO] Saving the final image at {output_path}')
# # # # # # # # # #     print(f'Total time : {round(time.time() - tic, 4)} s')
# # # # # # # # # #
# # # # # # # # # #
# # # # # # # # # # if __name__ == '__main__':
# # # # # # # # # #     # 图片路径为文件夹
# # # # # # # # # #     if os.path.isdir(args.img_path):
# # # # # # # # # #         img_list = os.listdir(args.img_path)
# # # # # # # # # #         print(img_list)
# # # # # # # # # #         for item in img_list:
# # # # # # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # # # # # #             main(os.path.join(args.img_path, item))
# # # # # # # # # #     # 单个图片
# # # # # # # # # #     else:
# # # # # # # # # #         main(args.img_path)
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # import os
# # # # # # # # # import random
# # # # # # # # # import time
# # # # # # # # # import argparse
# # # # # # # # # import numpy as np
# # # # # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # # # # import cv2
# # # # # # # # #
# # # # # # # # # import argparse
# # # # # # # # # import json
# # # # # # # # # import os
# # # # # # # # # import sys
# # # # # # # # # from pathlib import Path
# # # # # # # # # from threading import Thread
# # # # # # # # #
# # # # # # # # # import numpy as np
# # # # # # # # # import torch
# # # # # # # # # from tqdm import tqdm
# # # # # # # # #
# # # # # # # # # FILE = Path(__file__).resolve()
# # # # # # # # # ROOT = FILE.parents[0]  # YOLOv5 root directory
# # # # # # # # # if str(ROOT) not in sys.path:
# # # # # # # # #     sys.path.append(str(ROOT))  # add ROOT to PATH
# # # # # # # # # ROOT = ROOT.relative_to(Path.cwd())  # relative
# # # # # # # # #
# # # # # # # # # # 数据集类别名
# # # # # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # # # # yolov5s网络中的三个detect层
# # # # # # # # # target_layers = ['model.17', 'model.20', 'model.23']
# # # # # # # # #
# # # # # # # # # # Arguments
# # # # # # # # # parser = argparse.ArgumentParser()
# # # # # # # # # parser.add_argument('--model-path', type=str, default=ROOT / 'runs/train/exp481/weights/best.pt',
# # # # # # # # #                     help='Path to the model')
# # # # # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10065.jpg', help='input image path')
# # # # # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # # # # parser.add_argument('--img-size', type=int, default=640 * 2, help="input image size")
# # # # # # # # # parser.add_argument('--target-layer', type=str, default='model_17',
# # # # # # # # #                     help='The layer hierarchical address to which gradcam will applied,'
# # # # # # # # #                          ' the names should be separated by underline')
# # # # # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # # # # #                     help='do not show label and box on the heatmap')
# # # # # # # # # parser.add_argument('--alpha', type=float, default=0.5, help='transparency of heatmap')
# # # # # # # # # parser.add_argument('--heatmap-style', type=str, default='sci', choices=['sci', 'jet', 'hot', 'cool'],
# # # # # # # # #                     help='heatmap color style')
# # # # # # # # # args = parser.parse_args()
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def get_res_img(bbox, mask, res_img):
# # # # # # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(
# # # # # # # # #         np.uint8)
# # # # # # # # #
# # # # # # # # #     # 根据选择的风格应用不同的颜色映射
# # # # # # # # #     if args.heatmap_style == 'sci':
# # # # # # # # #         # 使用SCI论文常用的红色热力图
# # # # # # # # #         heatmap = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)  # 明确创建三通道数组
# # # # # # # # #         heatmap[..., 2] = mask.squeeze()  # 红色通道
# # # # # # # # #     elif args.heatmap_style == 'jet':
# # # # # # # # #         heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # # # # #     elif args.heatmap_style == 'hot':
# # # # # # # # #         heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_HOT)
# # # # # # # # #     elif args.heatmap_style == 'cool':
# # # # # # # # #         heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_COOL)
# # # # # # # # #
# # # # # # # # #     # 归一化
# # # # # # # # #     heatmap = (heatmap / 255).astype(np.float32)
# # # # # # # # #     res_img = (res_img / 255).astype(np.float32)
# # # # # # # # #
# # # # # # # # #     # 更精细的融合方式
# # # # # # # # #     if args.heatmap_style == 'sci':
# # # # # # # # #         # 对于SCI风格，使用更柔和的融合
# # # # # # # # #         mask_normalized = (mask / 255.0).astype(np.float32)
# # # # # # # # #         mask_normalized = np.clip(mask_normalized * 2, 0, 1)  # 增强对比度
# # # # # # # # #
# # # # # # # # #         # 创建红色热力图
# # # # # # # # #         red_map = np.zeros_like(res_img)
# # # # # # # # #         red_map[..., 2] = mask_normalized.squeeze() * 0.8  # 红色通道
# # # # # # # # #
# # # # # # # # #         # 调整原始图像的亮度来突出热力图
# # # # # # # # #         gray = cv2.cvtColor(res_img, cv2.COLOR_BGR2GRAY)
# # # # # # # # #         gray = np.stack([gray] * 3, axis=-1)
# # # # # # # # #         res_img = gray * 0.6 + res_img * 0.4
# # # # # # # # #
# # # # # # # # #         # 融合热力图
# # # # # # # # #         res_img = cv2.addWeighted(res_img, 1.0, red_map, args.alpha, 0)
# # # # # # # # #     else:
# # # # # # # # #         # 对于其他风格，使用标准融合
# # # # # # # # #         res_img = cv2.addWeighted(res_img, 1.0, heatmap, args.alpha, 0)
# # # # # # # # #
# # # # # # # # #     # 确保值在0-1之间
# # # # # # # # #     res_img = np.clip(res_img, 0, 1)
# # # # # # # # #     return res_img, heatmap
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # # # # #     img = cv2.imread('temp.jpg')
# # # # # # # # #
# # # # # # # # #     # Plots one bounding box on image img
# # # # # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # # # # #     if label:
# # # # # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # # # # #                     lineType=cv2.LINE_AA)
# # # # # # # # #     return img
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def main(img_path):
# # # # # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # # # # #     device = args.device
# # # # # # # # #     input_size = (args.img_size, args.img_size)
# # # # # # # # #     img = cv2.imread(img_path)
# # # # # # # # #     print('[INFO] Loading the model')
# # # # # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # # # # #     tic = time.time()
# # # # # # # # #
# # # # # # # # #     # 初始化一个空的综合热力图
# # # # # # # # #     combined_mask = None
# # # # # # # # #
# # # # # # # # #     # 获取所有层的 masks 并叠加
# # # # # # # # #     for target_layer in target_layers:
# # # # # # # # #         if args.method == 'gradcam':
# # # # # # # # #             saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # # #         elif args.method == 'gradcampp':
# # # # # # # # #             saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # # #
# # # # # # # # #         masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # # # # # # #         result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # # # # #         result = result[..., ::-1]
# # # # # # # # #
# # # # # # # # #         # 只在第一次获取原始图像和预测框信息
# # # # # # # # #         if combined_mask is None:
# # # # # # # # #             combined_mask = torch.zeros_like(masks[0])  # 初始化mask
# # # # # # # # #             res_img = result.copy()
# # # # # # # # #
# # # # # # # # #         # 将每层的 mask 相加
# # # # # # # # #         for mask in masks:
# # # # # # # # #             combined_mask += mask
# # # # # # # # #
# # # # # # # # #     # 归一化合并后的热力图
# # # # # # # # #     combined_mask = combined_mask / len(target_layers)
# # # # # # # # #
# # # # # # # # #     # 对热力图进行平滑处理
# # # # # # # # #     combined_mask_np = combined_mask.squeeze().cpu().numpy()
# # # # # # # # #     combined_mask_np = cv2.GaussianBlur(combined_mask_np, (9, 9), 0)
# # # # # # # # #     combined_mask = torch.from_numpy(combined_mask_np).unsqueeze(0).unsqueeze(0).to(combined_mask.device)
# # # # # # # # #
# # # # # # # # #     # 使用合并后的 mask 生成最终结果图
# # # # # # # # #     res_img, heat_map = get_res_img(bbox=None, mask=combined_mask, res_img=res_img)
# # # # # # # # #
# # # # # # # # #     # 绘制所有检测框和标签
# # # # # # # # #     for i, bbox in enumerate(boxes[0]):
# # # # # # # # #         cls_name = class_names[0][i]
# # # # # # # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # # # # # # #         res_img = plot_one_box(bbox, res_img, label=label, color=colors[int(names.index(cls_name))], line_thickness=3)
# # # # # # # # #
# # # # # # # # #     # 保存结果
# # # # # # # # #     imgae_name = os.path.basename(img_path)
# # # # # # # # #     save_path = f'{args.output_dir}{imgae_name[:-4]}'
# # # # # # # # #     if not os.path.exists(save_path):
# # # # # # # # #         os.makedirs(save_path)
# # # # # # # # #
# # # # # # # # #     # 保存热力图和融合图
# # # # # # # # #     output_path = f'{save_path}/combined_{args.method}_{args.heatmap_style}.jpg'
# # # # # # # # #     cv2.imwrite(output_path, res_img * 255)
# # # # # # # # #
# # # # # # # # #     # 单独保存热力图
# # # # # # # # #     heatmap_path = f'{save_path}/heatmap_{args.method}_{args.heatmap_style}.jpg'
# # # # # # # # #     cv2.imwrite(heatmap_path, heat_map * 255)
# # # # # # # # #
# # # # # # # # #     print(f'[INFO] Saving the final image at {output_path}')
# # # # # # # # #     print(f'Total time : {round(time.time() - tic, 4)} s')
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # if __name__ == '__main__':
# # # # # # # # #     # 图片路径为文件夹
# # # # # # # # #     if os.path.isdir(args.img_path):
# # # # # # # # #         img_list = os.listdir(args.img_path)
# # # # # # # # #         print(img_list)
# # # # # # # # #         for item in img_list:
# # # # # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # # # # #             main(os.path.join(args.img_path, item))
# # # # # # # # #     # 单个图片
# # # # # # # # #     else:
# # # # # # # # #         main(args.img_path)
# # # # # # # #
# # # # # # # #
# # # # # # # # # import os
# # # # # # # # # import random
# # # # # # # # # import time
# # # # # # # # # import argparse
# # # # # # # # # import numpy as np
# # # # # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # # # # import cv2
# # # # # # # # #
# # # # # # # # # import argparse
# # # # # # # # # import json
# # # # # # # # # import os
# # # # # # # # # import sys
# # # # # # # # # from pathlib import Path
# # # # # # # # # from threading import Thread
# # # # # # # # #
# # # # # # # # # import numpy as np
# # # # # # # # # import torch
# # # # # # # # # from tqdm import tqdm
# # # # # # # # #
# # # # # # # # # FILE = Path(__file__).resolve()
# # # # # # # # # ROOT = FILE.parents[0]  # YOLOv5 root directory
# # # # # # # # # if str(ROOT) not in sys.path:
# # # # # # # # #     sys.path.append(str(ROOT))  # add ROOT to PATH
# # # # # # # # # ROOT = ROOT.relative_to(Path.cwd())  # relative
# # # # # # # # #
# # # # # # # # # # 数据集类别名
# # # # # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # # #
# # # # # # # # # # Arguments
# # # # # # # # # parser = argparse.ArgumentParser()
# # # # # # # # # parser.add_argument('--model-path', type=str, default=ROOT / 'runs/train/exp481/weights/best.pt',
# # # # # # # # #                     help='Path to the model')
# # # # # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10065.jpg', help='input image path')
# # # # # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # # # # parser.add_argument('--img-size', type=int, default=640, help="input image size")  # 恢复默认640大小
# # # # # # # # # parser.add_argument('--target-layer', type=str, default='model.17',
# # # # # # # # #                     help='The layer hierarchical address to which gradcam will applied')
# # # # # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # # # # #                     help='do not show label and box on the heatmap')
# # # # # # # # # args = parser.parse_args()
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def get_res_img(mask, res_img):
# # # # # # # # #     # 确保mask是单通道的[H, W]形状
# # # # # # # # #     mask = mask.squeeze().mul(255).add_(0.5).clamp_(0, 255).detach().cpu().numpy().astype(np.uint8)
# # # # # # # # #
# # # # # # # # #     # 应用JET颜色映射
# # # # # # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # # # # #
# # # # # # # # #     # 转换为float32并归一化
# # # # # # # # #     heatmap = heatmap.astype(np.float32) / 255
# # # # # # # # #     res_img = res_img.astype(np.float32) / 255
# # # # # # # # #
# # # # # # # # #     # 叠加热力图和原图
# # # # # # # # #     overlayed_img = cv2.addWeighted(res_img, 0.5, heatmap, 0.5, 0)
# # # # # # # # #
# # # # # # # # #     # 确保值在0-1之间
# # # # # # # # #     overlayed_img = np.clip(overlayed_img, 0, 1)
# # # # # # # # #
# # # # # # # # #     return overlayed_img, heatmap
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # # # # #     img = cv2.imread('temp.jpg')
# # # # # # # # #
# # # # # # # # #     # Plots one bounding box on image img
# # # # # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # # # # #     if label:
# # # # # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # # # # #                     lineType=cv2.LINE_AA)
# # # # # # # # #     return img
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # def main(img_path):
# # # # # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # # # # #     device = args.device
# # # # # # # # #     input_size = (args.img_size, args.img_size)
# # # # # # # # #     img = cv2.imread(img_path)
# # # # # # # # #     print('[INFO] Loading the model')
# # # # # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # # # # #     tic = time.time()
# # # # # # # # #
# # # # # # # # #     # 只使用指定的单个目标层
# # # # # # # # #     if args.method == 'gradcam':
# # # # # # # # #         saliency_method = YOLOV5GradCAM(model=model, layer_name=args.target_layer, img_size=input_size)
# # # # # # # # #     elif args.method == 'gradcampp':
# # # # # # # # #         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=args.target_layer, img_size=input_size)
# # # # # # # # #
# # # # # # # # #     # 获取单层的热力图
# # # # # # # # #     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # # # # # # #     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # # # # #     result = result[..., ::-1]  # convert to bgr
# # # # # # # # #
# # # # # # # # #     # 保存设置
# # # # # # # # #     imgae_name = os.path.basename(img_path)
# # # # # # # # #     save_path = f'{args.output_dir}{imgae_name[:-4]}'
# # # # # # # # #     if not os.path.exists(save_path):
# # # # # # # # #         os.makedirs(save_path)
# # # # # # # # #
# # # # # # # # #     # 对每个检测目标生成热力图
# # # # # # # # #     for i, mask in enumerate(masks):
# # # # # # # # #         res_img = result.copy()
# # # # # # # # #         bbox, cls_name = boxes[0][i], class_names[0][i]
# # # # # # # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # # # # # # #
# # # # # # # # #         # 获取目标的热力图
# # # # # # # # #         res_img, heat_map = get_res_img(mask, res_img)
# # # # # # # # #
# # # # # # # # #         # 绘制边界框和标签
# # # # # # # # #         res_img = plot_one_box(bbox, res_img, label=label,
# # # # # # # # #                                color=colors[int(names.index(cls_name))],
# # # # # # # # #                                line_thickness=3)
# # # # # # # # #
# # # # # # # # #         # 保存结果
# # # # # # # # #         output_path = f'{save_path}/{args.method}_{args.target_layer}_{i}.jpg'
# # # # # # # # #         cv2.imwrite(output_path, res_img * 255)
# # # # # # # # #         print(f'[INFO] Saved: {output_path}')
# # # # # # # # #
# # # # # # # # #     print(f'Total time : {round(time.time() - tic, 4)} s')
# # # # # # # # #
# # # # # # # # #
# # # # # # # # # if __name__ == '__main__':
# # # # # # # # #     # 图片路径为文件夹
# # # # # # # # #     if os.path.isdir(args.img_path):
# # # # # # # # #         img_list = os.listdir(args.img_path)
# # # # # # # # #         print(img_list)
# # # # # # # # #         for item in img_list:
# # # # # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # # # # #             main(os.path.join(args.img_path, item))
# # # # # # # # #     # 单个图片
# # # # # # # # #     else:
# # # # # # # # #         main(args.img_path)
# # # # # # # #
# # # # # # # # import os
# # # # # # # # import random
# # # # # # # # import time
# # # # # # # # import argparse
# # # # # # # # import numpy as np
# # # # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # # # import cv2
# # # # # # # # # 数据集类别名
# # # # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # # # yolov5s网络中的三个detect层
# # # # # # # # # target_layers = ['model.17.cv3', 'model.20.cv3', 'model.23.cv3']
# # # # # # # # target_layers = ['model.17.cv3']
# # # # # # # #
# # # # # # # # # Arguments
# # # # # # # # parser = argparse.ArgumentParser()
# # # # # # # # parser.add_argument('--model-path', type=str, default='runs/train/exp481/weights/best.pt',
# # # # # # # #                     help='Path to the model')
# # # # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10001.jpg', help='input image path')
# # # # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # # # parser.add_argument('--img-size', type=int, default=640, help="input image size")  # 恢复默认640大小
# # # # # # # # parser.add_argument('--target-layer', type=str, default='model.17.cv3',
# # # # # # # #                     help='The layer hierarchical address to which gradcam will applied')
# # # # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # # # #                     help='do not show label and box on the heatmap')
# # # # # # # # args = parser.parse_args()
# # # # # # # #
# # # # # # # #
# # # # # # # # def get_res_img(bbox, mask, res_img):
# # # # # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(
# # # # # # # #         np.uint8)
# # # # # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # # # #     # n_heatmat = (Box.fill_outer_box(heatmap, bbox) / 255).astype(np.float32)
# # # # # # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # # # # # #     res_img = res_img / 255
# # # # # # # #     res_img = cv2.add(res_img, n_heatmat)
# # # # # # # #     res_img = (res_img / res_img.max())
# # # # # # # #     return res_img, n_heatmat
# # # # # # # #
# # # # # # # #
# # # # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # # # #     img = cv2.imread('temp.jpg')
# # # # # # # #
# # # # # # # #     # Plots one bounding box on image img
# # # # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # # # #     if label:
# # # # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # # # #                     lineType=cv2.LINE_AA)
# # # # # # # #     return img
# # # # # # # #
# # # # # # # #
# # # # # # # # # 检测单个图片
# # # # # # # # def main(img_path):
# # # # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # # # #     device = args.device
# # # # # # # #     input_size = (args.img_size, args.img_size)
# # # # # # # #     # 读入图片
# # # # # # # #     img = cv2.imread(img_path)  # 读取图像格式：BGR
# # # # # # # #     print('[INFO] Loading the model')
# # # # # # # #     # 实例化YOLOv5模型，得到检测结果
# # # # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # # # #     # img[..., ::-1]: BGR --> RGB
# # # # # # # #     # (480, 640, 3) --> (1, 3, 480, 640)
# # # # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # # # #     tic = time.time()
# # # # # # # #     # 遍历三层检测层
# # # # # # # #     for target_layer in target_layers:
# # # # # # # #         # 获取grad-cam方法
# # # # # # # #         if args.method == 'gradcam':
# # # # # # # #             saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # #         elif args.method == 'gradcampp':
# # # # # # # #             saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layer, img_size=input_size)
# # # # # # # #         masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)  # 得到预测结果
# # # # # # # #         result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # # # #         result = result[..., ::-1]  # convert to bgr
# # # # # # # #         # 保存设置
# # # # # # # #         imgae_name = os.path.basename(img_path)  # 获取图片名
# # # # # # # #         save_path = f'{args.output_dir}{imgae_name[:-4]}/{args.method}'
# # # # # # # #         if not os.path.exists(save_path):
# # # # # # # #             os.makedirs(save_path)
# # # # # # # #         print(f'[INFO] Saving the final image at {save_path}')
# # # # # # # #         # 遍历每张图片中的每个目标
# # # # # # # #         for i, mask in enumerate(masks):
# # # # # # # #             # 遍历图片中的每个目标
# # # # # # # #             res_img = result.copy()
# # # # # # # #             # 获取目标的位置和类别信息
# # # # # # # #             bbox, cls_name = boxes[0][i], class_names[0][i]
# # # # # # # #             label = f'{cls_name} {conf[0][i]}'  # 类别+置信分数
# # # # # # # #             # 获取目标的热力图
# # # # # # # #             res_img, heat_map = get_res_img(bbox, mask, res_img)
# # # # # # # #             res_img = plot_one_box(bbox, res_img, label=label, color=colors[int(names.index(cls_name))],
# # # # # # # #                                    line_thickness=3)
# # # # # # # #             # 缩放到原图片大小
# # # # # # # #             res_img = cv2.resize(res_img, dsize=(img.shape[:-1][::-1]))
# # # # # # # #             output_path = f'{save_path}/{target_layer[6:8]}_{i}.jpg'
# # # # # # # #             cv2.imwrite(output_path, res_img)
# # # # # # # #             print(f'{target_layer[6:8]}_{i}.jpg done!!')
# # # # # # # #     print(f'Total time : {round(time.time() - tic, 4)} s')
# # # # # # # #
# # # # # # # #
# # # # # # # # if __name__ == '__main__':
# # # # # # # #     # 图片路径为文件夹
# # # # # # # #     if os.path.isdir(args.img_path):
# # # # # # # #         img_list = os.listdir(args.img_path)
# # # # # # # #         print(img_list)
# # # # # # # #         for item in img_list:
# # # # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # # # #             main(os.path.join(args.img_path, item))
# # # # # # # #     # 单个图片
# # # # # # # #     else:
# # # # # # # #         main(args.img_path)
# # # # # # #
# # # # # # #
# # # # # # # # import os
# # # # # # # # import random
# # # # # # # # import time
# # # # # # # # import argparse
# # # # # # # # import numpy as np
# # # # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # # # import cv2
# # # # # # # # import torch
# # # # # # # #
# # # # # # # # # 数据集类别名
# # # # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # # # 使用单个检测层
# # # # # # # # target_layers = ['model.17.cv3']
# # # # # # # #
# # # # # # # # # Arguments
# # # # # # # # parser = argparse.ArgumentParser()
# # # # # # # # parser.add_argument('--model-path', type=str, default='runs/train/exp481/weights/best.pt',
# # # # # # # #                     help='Path to the model')
# # # # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10065.jpg', help='input image path')
# # # # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # # # parser.add_argument('--img-size', type=int, default=640, help="input image size")
# # # # # # # # parser.add_argument('--target-layer', type=str, default='model.17.cv3',
# # # # # # # #                     help='The layer hierarchical address to which gradcam will applied')
# # # # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # # # #                     help='do not show label and box on the heatmap')
# # # # # # # # args = parser.parse_args()
# # # # # # # #
# # # # # # # #
# # # # # # # # def get_res_img(mask, res_img):
# # # # # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# # # # # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # # # # # #     res_img = res_img / 255
# # # # # # # #     res_img = cv2.add(res_img, n_heatmat)
# # # # # # # #     res_img = (res_img / res_img.max())
# # # # # # # #     return res_img, n_heatmat
# # # # # # # #
# # # # # # # #
# # # # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # # # #     img = cv2.imread('temp.jpg')
# # # # # # # #
# # # # # # # #     # Plots one bounding box on image img
# # # # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # # # #     if label:
# # # # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # # # #                     lineType=cv2.LINE_AA)
# # # # # # # #     return img
# # # # # # # #
# # # # # # # #
# # # # # # # # def main(img_path):
# # # # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # # # #     device = args.device
# # # # # # # #     input_size = (args.img_size, args.img_size)
# # # # # # # #
# # # # # # # #     # 读入图片
# # # # # # # #     img = cv2.imread(img_path)
# # # # # # # #     if img is None:
# # # # # # # #         print(f"Error: Could not read image at {img_path}")
# # # # # # # #         return
# # # # # # # #
# # # # # # # #     print('[INFO] Loading the model')
# # # # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # # # #     tic = time.time()
# # # # # # # #
# # # # # # # #     # 初始化Grad-CAM
# # # # # # # #     if args.method == 'gradcam':
# # # # # # # #         saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
# # # # # # # #     elif args.method == 'gradcampp':
# # # # # # # #         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)
# # # # # # # #
# # # # # # # #     # 获取热力图和检测结果
# # # # # # # #     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # # # # # #     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # # # #     result = result[..., ::-1]  # convert to bgr
# # # # # # # #
# # # # # # # #     # 合并所有目标的热力图
# # # # # # # #     combined_mask = torch.zeros_like(masks[0])
# # # # # # # #     for mask in masks:
# # # # # # # #         combined_mask = torch.max(combined_mask, mask)  # 取各位置最大值
# # # # # # # #
# # # # # # # #     # 生成完整热力图
# # # # # # # #     final_img, heat_map = get_res_img(combined_mask, result)
# # # # # # # #
# # # # # # # #     # 绘制所有检测框和标签
# # # # # # # #     for i, bbox in enumerate(boxes[0]):
# # # # # # # #         cls_name = class_names[0][i]
# # # # # # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # # # # # #         final_img = plot_one_box(bbox, final_img,
# # # # # # # #                                  label=label,
# # # # # # # #                                  color=colors[int(names.index(cls_name))],
# # # # # # # #                                  line_thickness=2)
# # # # # # # #
# # # # # # # #     # 保存结果
# # # # # # # #     imgae_name = os.path.basename(img_path)
# # # # # # # #     save_path = f'{args.output_dir}'
# # # # # # # #     if not os.path.exists(save_path):
# # # # # # # #         os.makedirs(save_path)
# # # # # # # #
# # # # # # # #     # 保存最终结果
# # # # # # # #     output_path = f'{save_path}/{imgae_name[:-4]}_full_result.jpg'
# # # # # # # #     cv2.imwrite(output_path, final_img * 255)
# # # # # # # #     print(f'[INFO] Saved final result at: {output_path}')
# # # # # # # #
# # # # # # # #     # 可选：单独保存热力图
# # # # # # # #     heatmap_path = f'{save_path}/{imgae_name[:-4]}_heatmap.jpg'
# # # # # # # #     cv2.imwrite(heatmap_path, heat_map * 255)
# # # # # # # #
# # # # # # # #     print(f'Total time: {round(time.time() - tic, 4)} s')
# # # # # # # #
# # # # # # # #
# # # # # # # # if __name__ == '__main__':
# # # # # # # #     # 图片路径为文件夹
# # # # # # # #     if os.path.isdir(args.img_path):
# # # # # # # #         img_list = os.listdir(args.img_path)
# # # # # # # #         print(img_list)
# # # # # # # #         for item in img_list:
# # # # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # # # #             main(os.path.join(args.img_path, item))
# # # # # # # #     # 单个图片
# # # # # # # #     else:
# # # # # # # #         main(args.img_path)
# # # # # # #
# # # # # # #
# # # # # # import os
# # # # # # import random
# # # # # # import time
# # # # # # import argparse
# # # # # # import numpy as np
# # # # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # # # import cv2
# # # # # # import torch
# # # # # #
# # # # # # # 数据集类别名
# # # # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # # # 使用单个检测层
# # # # # # target_layers = ['model.17.cv3']
# # # # # #
# # # # # # # Arguments
# # # # # # parser = argparse.ArgumentParser()
# # # # # # parser.add_argument('--model-path', type=str, default='runs/train/exp481/weights/best.pt',
# # # # # #                     help='Path to the model')
# # # # # # parser.add_argument('--img-path', type=str, default='hotimage/10065.jpg', help='input image path')
# # # # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # # # parser.add_argument('--img-size', type=int, default=640, help="input image size")
# # # # # # parser.add_argument('--target-layer', type=str, default='model.17.cv3',
# # # # # #                     help='The layer hierarchical address to which gradcam will applied')
# # # # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # # # parser.add_argument('--no_text_box', action='store_true',
# # # # # #                     help='do not show label and box on the heatmap')
# # # # # # args = parser.parse_args()
# # # # # #
# # # # # #
# # # # # # def get_res_img(mask, res_img):
# # # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# # # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # # # #     res_img = res_img / 255
# # # # # #     res_img = cv2.add(res_img, n_heatmat)
# # # # # #     res_img = (res_img / res_img.max())
# # # # # #     return res_img, n_heatmat
# # # # # #
# # # # # #
# # # # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # # # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # # # #     img = cv2.imread('temp.jpg')
# # # # # #
# # # # # #     # Plots one bounding box on image img
# # # # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # # # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # # # #     if label:
# # # # # #         tf = max(tl - 1, 1)  # font thickness
# # # # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # # # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # # # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # # # # #                     lineType=cv2.LINE_AA)
# # # # # #     return img
# # # # # #
# # # # # #
# # # # # # def main(img_path):
# # # # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # # # #     device = args.device
# # # # # #     input_size = (args.img_size, args.img_size)
# # # # # #
# # # # # #     # 读入图片
# # # # # #     img = cv2.imread(img_path)
# # # # # #     if img is None:
# # # # # #         print(f"Error: Could not read image at {img_path}")
# # # # # #         return
# # # # # #
# # # # # #     print('[INFO] Loading the model')
# # # # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # # # #     tic = time.time()
# # # # # #
# # # # # #     # 初始化Grad-CAM
# # # # # #     if args.method == 'gradcam':
# # # # # #         saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
# # # # # #     elif args.method == 'gradcampp':
# # # # # #         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)
# # # # # #
# # # # # #     # 获取热力图和检测结果
# # # # # #     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # # # #     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # # # #     result = result[..., ::-1]  # convert to bgr
# # # # # #
# # # # # #     # 合并所有目标的热力图
# # # # # #     combined_mask = torch.zeros_like(masks[0])
# # # # # #     for mask in masks:
# # # # # #         combined_mask = torch.max(combined_mask, mask)  # 取各位置最大值
# # # # # #
# # # # # #     # 生成完整热力图
# # # # # #     final_img, heat_map = get_res_img(combined_mask, result)
# # # # # #
# # # # # #     # 绘制所有检测框和标签
# # # # # #     for i, bbox in enumerate(boxes[0]):
# # # # # #         cls_name = class_names[0][i]
# # # # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # # # #         color = colors[int(names.index(cls_name))]
# # # # # #
# # # # # #         # 在原图上绘制检测框和标签
# # # # # #         final_img = plot_one_box(bbox, final_img,
# # # # # #                                  label=label,
# # # # # #                                  color=color,
# # # # # #                                  line_thickness=2)
# # # # # #
# # # # # #         # 在热力图上也绘制检测框和标签
# # # # # #         heat_map_with_boxes = (heat_map * 255).astype(np.uint8)
# # # # # #         heat_map_with_boxes = cv2.cvtColor(heat_map_with_boxes, cv2.COLOR_BGR2RGB)
# # # # # #         heat_map_with_boxes = plot_one_box(bbox, heat_map_with_boxes / 255.,
# # # # # #                                            label=label,
# # # # # #                                            color=color,
# # # # # #                                            line_thickness=2)
# # # # # #
# # # # # #     # 保存结果
# # # # # #     imgae_name = os.path.basename(img_path)
# # # # # #     save_path = f'{args.output_dir}'
# # # # # #     if not os.path.exists(save_path):
# # # # # #         os.makedirs(save_path)
# # # # # #
# # # # # #     # 保存最终结果
# # # # # #     output_path = f'{save_path}/{imgae_name[:-4]}_full_result.jpg'
# # # # # #     cv2.imwrite(output_path, final_img * 255)
# # # # # #     print(f'[INFO] Saved final result at: {output_path}')
# # # # # #
# # # # # #     # 保存带检测框的热力图
# # # # # #     heatmap_with_boxes_path = f'{save_path}/{imgae_name[:-4]}_heatmap_with_boxes.jpg'
# # # # # #     cv2.imwrite(heatmap_with_boxes_path, heat_map_with_boxes * 255)
# # # # # #     print(f'[INFO] Saved heatmap with boxes at: {heatmap_with_boxes_path}')
# # # # # #
# # # # # #     # 可选：单独保存原始热力图
# # # # # #     heatmap_path = f'{save_path}/{imgae_name[:-4]}_heatmap.jpg'
# # # # # #     cv2.imwrite(heatmap_path, heat_map * 255)
# # # # # #
# # # # # #     print(f'Total time: {round(time.time() - tic, 4)} s')
# # # # # #
# # # # # #
# # # # # # if __name__ == '__main__':
# # # # # #     # 图片路径为文件夹
# # # # # #     if os.path.isdir(args.img_path):
# # # # # #         img_list = os.listdir(args.img_path)
# # # # # #         print(img_list)
# # # # # #         for item in img_list:
# # # # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # # # #             main(os.path.join(args.img_path, item))
# # # # # #     # 单个图片
# # # # # #     else:
# # # # # #         main(args.img_path)
# # # # # #
# # # # #
# # # # #
# # # # import os
# # # # import random
# # # # import time
# # # # import argparse
# # # # import numpy as np
# # # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # # import cv2
# # # # import torch
# # # #
# # # # # 数据集类别名
# # # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # # 使用单个检测层
# # # # target_layers = ['model_17_cv3','model_20_cv3','model_23_cv3']
# # # #
# # # # # Arguments
# # # # parser = argparse.ArgumentParser()
# # # # parser.add_argument('--model-path', type=str, default='runs/train/exp487/weights/best.pt',
# # # #                     help='Path to the model')
# # # # parser.add_argument('--img-path', type=str, default='hotimage/10013.jpg', help='input image path')
# # # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # # parser.add_argument('--img-size', type=int, default=640*2, help="input image size")
# # # # parser.add_argument('--target-layer', type=str, default='model_17_cv3',
# # # #                     help='The layer hierarchical address to which gradcam will applied')
# # # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # # parser.add_argument('--no_text_box', action='store_true',
# # # #                     help='do not show label and box on the heatmap')
# # # # args = parser.parse_args()
# # # #
# # # #
# # # # def get_res_img(mask, res_img):
# # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # #     res_img = res_img / 255
# # # #     res_img = cv2.add(res_img, n_heatmat)
# # # #     res_img = (res_img / res_img.max())
# # # #     return res_img, n_heatmat
# # # #
# # # #
# # # # # def get_res_img(mask, res_img):
# # # # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# # # # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # # # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # # # #     res_img = res_img / 255
# # # # #
# # # # #     # 修改融合比例，增加原始图像的可见性
# # # # #     alpha = 0.1  # 热力图透明度，可调整这个值 (0-1之间)
# # # # #     res_img = cv2.addWeighted(res_img, 1 - alpha, n_heatmat, alpha, 0)
# # # # #
# # # # #     # 确保图像值在合理范围内
# # # # #     res_img = np.clip(res_img, 0, 1)
# # # # #     return res_img, n_heatmat
# # # #
# # # #
# # # # def plot_one_box(x, img, color=None, label=None, line_thickness=3, alpha=0.5):
# # # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # # #     img = cv2.imread('temp.jpg')
# # # #
# # # #     # Create an overlay image for the bounding box and label
# # # #     overlay = img.copy()
# # # #
# # # #     # Plots one bounding box on image img
# # # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # # #     cv2.rectangle(overlay, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # # #     if label:
# # # #         tf = max(tl - 1, 1)  # font thickness
# # # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # # #         cv2.rectangle(overlay, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # # #         cv2.putText(overlay, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255],
# # # #                     thickness=tf,
# # # #                     lineType=cv2.LINE_AA)
# # # #
# # # #     # Apply the overlay with transparency
# # # #     cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
# # # #     return img
# # # #
# # # #
# # # # def main(img_path):
# # # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # # #     device = args.device
# # # #     input_size = (args.img_size, args.img_size)
# # # #
# # # #     # 读入图片
# # # #     img = cv2.imread(img_path)
# # # #     if img is None:
# # # #         print(f"Error: Could not read image at {img_path}")
# # # #         return
# # # #
# # # #     print('[INFO] Loading the model')
# # # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # # #     torch_img = model.preprocessing(img[..., ::-1])
# # # #     tic = time.time()
# # # #
# # # #     # 初始化Grad-CAM
# # # #     if args.method == 'gradcam':
# # # #         saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
# # # #     elif args.method == 'gradcampp':
# # # #         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)
# # # #
# # # #     # 获取热力图和检测结果
# # # #     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# # # #     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # # #     result = result[..., ::-1]  # convert to bgr
# # # #
# # # #     # 合并所有目标的热力图
# # # #     combined_mask = torch.zeros_like(masks[0])
# # # #     for mask in masks:
# # # #         combined_mask = torch.max(combined_mask, mask)  # 取各位置最大值
# # # #
# # # #     # 生成热力图
# # # #     final_img, heat_map = get_res_img(combined_mask, result)
# # # #
# # # #     # 绘制所有检测框和标签
# # # #     for i, bbox in enumerate(boxes[0]):
# # # #         cls_name = class_names[0][i]
# # # #         label = f'{cls_name} {conf[0][i]:.2f}'
# # # #         color = colors[int(names.index(cls_name))]
# # # #
# # # #         # 在原图上绘制检测框和标签
# # # #         final_img = plot_one_box(bbox, final_img,
# # # #                                  label=label,
# # # #                                  color=color,
# # # #                                  line_thickness=2)
# # # #
# # # #         # 在热力图上也绘制检测框和标签，但不改变热力图的颜色
# # # #         heat_map_with_boxes = (heat_map * 255).astype(np.uint8)
# # # #         heat_map_with_boxes = cv2.cvtColor(heat_map_with_boxes, cv2.COLOR_BGR2RGB)
# # # #
# # # #         # 使用plot_one_box函数绘制透明的检测框和标签
# # # #         heat_map_with_boxes = plot_one_box(bbox, heat_map_with_boxes,
# # # #                                            label=label,
# # # #                                            color=color,
# # # #                                            line_thickness=2,
# # # #                                            alpha=0.5)
# # # #
# # # #     # 保存结果
# # # #     imgae_name = os.path.basename(img_path)
# # # #     save_path = f'{args.output_dir}'
# # # #     if not os.path.exists(save_path):
# # # #         os.makedirs(save_path)
# # # #
# # # #     # 保存最终结果
# # # #     output_path = f'{save_path}/{imgae_name[:-4]}_full_result.jpg'
# # # #     cv2.imwrite(output_path, final_img * 255)
# # # #     print(f'[INFO] Saved final result at: {output_path}')
# # # #
# # # #     # 保存带检测框的热力图
# # # #     heatmap_with_boxes_path = f'{save_path}/{imgae_name[:-4]}_heatmap_with_boxes.jpg'
# # # #     cv2.imwrite(heatmap_with_boxes_path, heat_map_with_boxes * 255)
# # # #     print(f'[INFO] Saved heatmap with boxes at: {heatmap_with_boxes_path}')
# # # #
# # # #     # 可选：单独保存原始热力图
# # # #     heatmap_path = f'{save_path}/{imgae_name[:-4]}_heatmap.jpg'
# # # #     cv2.imwrite(heatmap_path, heat_map * 255)
# # # #
# # # #     print(f'Total time: {round(time.time() - tic, 4)} s')
# # # #
# # # #
# # # # if __name__ == '__main__':
# # # #     # 图片路径为文件夹
# # # #     if os.path.isdir(args.img_path):
# # # #         img_list = os.listdir(args.img_path)
# # # #         print(img_list)
# # # #         for item in img_list:
# # # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # # #             main(os.path.join(args.img_path, item))
# # # #     # 单个图片
# # # #     else:
# # # #         main(args.img_path)
# # # #
# #
# #
# # import os
# # import random
# # import time
# # import argparse
# # import numpy as np
# # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # import cv2
# # import torch
# #
# # # 数据集类别名
# # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # 使用单个检测层
# # target_layers = ['model_17_cv3', 'model_20_cv3', 'model_23_cv3']
# #
# # # Arguments
# # parser = argparse.ArgumentParser()
# # parser.add_argument('--model-path', type=str, default='runs/train/exp487/weights/best.pt',
# #                     help='Path to the model')
# # parser.add_argument('--img-path', type=str, default='hotimage/10013.jpg', help='input image path')
# # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # parser.add_argument('--img-size', type=int, default=640 * 2, help="input image size")
# # parser.add_argument('--target-layer', type=str, default='model_17_cv3',
# #                     help='The layer hierarchical address to which gradcam will applied')
# # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # parser.add_argument('--no_text_box', action='store_true',
# #                     help='do not show label and box on the heatmap')
# # parser.add_argument('--heatmap-threshold', type=float, default=0.3,
# #                     help='Threshold for heatmap to show only significant regions (0-1)')
# # parser.add_argument('--heatmap-alpha', type=float, default=0.5,
# #                     help='Transparency of heatmap overlay (0-1)')
# # args = parser.parse_args()
# #
# #
# # def get_res_img(mask, res_img, threshold=0.7, alpha=0.5):  # 增加了alpha的默认值
# #     # Convert mask to numpy and normalize to [0, 255]
# #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# #
# #     # Threshold to get significant regions
# #     _, mask_thresholded = cv2.threshold(mask, int(threshold * 255), 255, cv2.THRESH_TOZERO)
# #
# #     # Apply JET colormap (BGR format)
# #     heatmap = cv2.applyColorMap(mask_thresholded, cv2.COLORMAP_JET)
# #
# #     # Convert original image to float32 (BGR format)
# #     res_img_float = (res_img / 255).astype(np.float32)
# #
# #     # Convert heatmap to float32 (BGR format)
# #     heatmap_float = (heatmap / 255).astype(np.float32)
# #
# #     # Create a binary mask for visible regions (BGR format)
# #     mask_visible = (cv2.cvtColor(mask_thresholded, cv2.COLOR_GRAY2BGR) > 0).astype(np.float32)
# #
# #     # Blend heatmap on significant regions while preserving original image
# #     blended_img = res_img_float * (1 - mask_visible * alpha) + heatmap_float * (mask_visible * alpha)
# #
# #     # Clip and return (BGR format)
# #     return np.clip(blended_img, 0, 1), heatmap_float
# #
# # def plot_one_box(x, img, color=None, label=None, line_thickness=3, alpha=0.5):
# #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# #     img = cv2.imread('temp.jpg')
# #
# #     # Create an overlay image for the bounding box and label
# #     overlay = img.copy()
# #
# #     # Plots one bounding box on image img
# #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# #     color = color or [random.randint(0, 255) for _ in range(3)]
# #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# #     cv2.rectangle(overlay, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# #     if label:
# #         tf = max(tl - 1, 1)  # font thickness
# #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# #         cv2.rectangle(overlay, c1, c2, color, -1, cv2.LINE_AA)  # filled
# #         cv2.putText(overlay, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255],
# #                     thickness=tf,
# #                     lineType=cv2.LINE_AA)
# #
# #     # Apply the overlay with transparency
# #     cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
# #     return img
# #
# #
# # def main(img_path):
# #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# #     device = args.device
# #     input_size = (args.img_size, args.img_size)
# #
# #     # 读入图片
# #     img = cv2.imread(img_path)
# #     if img is None:
# #         print(f"Error: Could not read image at {img_path}")
# #         return
# #
# #     print('[INFO] Loading the model')
# #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# #     torch_img = model.preprocessing(img[..., ::-1])
# #     tic = time.time()
# #
# #     # 初始化Grad-CAM
# #     if args.method == 'gradcam':
# #         saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
# #     elif args.method == 'gradcampp':
# #         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)
# #
# #     # 获取热力图和检测结果
# #     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
# #     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# #     result = result[..., ::-1]  # convert to bgr
# #
# #     # 合并所有目标的热力图
# #     combined_mask = torch.zeros_like(masks[0])
# #     for mask in masks:
# #         combined_mask = torch.max(combined_mask, mask)  # 取各位置最大值
# #
# #     # 生成热力图（只显示显著区域）
# #     final_img, heat_map = get_res_img(combined_mask, result, threshold=args.heatmap_threshold, alpha=args.heatmap_alpha)
# #
# #     # 绘制所有检测框和标签
# #     for i, bbox in enumerate(boxes[0]):
# #         cls_name = class_names[0][i]
# #         label = f'{cls_name} {conf[0][i]:.2f}'
# #         color = colors[int(names.index(cls_name))]
# #
# #         # 在原图上绘制检测框和标签
# #         final_img = plot_one_box(bbox, final_img,
# #                                  label=label,
# #                                  color=color,
# #                                  line_thickness=2)
# #
# #         # 在热力图上绘制检测框和标签（可选）
# #         heat_map_with_boxes = (heat_map * 255).astype(np.uint8)
# #         heat_map_with_boxes = cv2.cvtColor(heat_map_with_boxes, cv2.COLOR_BGR2RGB)
# #         heat_map_with_boxes = plot_one_box(bbox, heat_map_with_boxes,
# #                                            label=label,
# #                                            color=color,
# #                                            line_thickness=2,
# #                                            alpha=0.5)
# #
# #     # 保存结果
# #     imgae_name = os.path.basename(img_path)
# #     save_path = f'{args.output_dir}'
# #     if not os.path.exists(save_path):
# #         os.makedirs(save_path)
# #
# #     # 保存最终结果
# #     output_path = f'{save_path}/{imgae_name[:-4]}_full_result.jpg'
# #     cv2.imwrite(output_path, (final_img * 255).astype(np.uint8))
# #     print(f'[INFO] Saved final result at: {output_path}')
# #
# #     # 保存带检测框的热力图
# #     heatmap_with_boxes_path = f'{save_path}/{imgae_name[:-4]}_heatmap_with_boxes.jpg'
# #     cv2.imwrite(heatmap_with_boxes_path, (heat_map_with_boxes * 255).astype(np.uint8))
# #     print(f'[INFO] Saved heatmap with boxes at: {heatmap_with_boxes_path}')
# #
# #     # 可选：单独保存原始热力图
# #     heatmap_path = f'{save_path}/{imgae_name[:-4]}_heatmap.jpg'
# #     cv2.imwrite(heatmap_path, (heat_map * 255).astype(np.uint8))
# #
# #     print(f'Total time: {round(time.time() - tic, 4)} s')
# #
# #
# # if __name__ == '__main__':
# #     # 图片路径为文件夹
# #     if os.path.isdir(args.img_path):
# #         img_list = os.listdir(args.img_path)
# #         print(img_list)
# #         for item in img_list:
# #             # 依次获取文件夹中的图片名，组合成图片的路径
# #             main(os.path.join(args.img_path, item))
# #     # 单个图片
# #     else:
# #         main(args.img_path)
# #
# import os
# import random
# import time
# import argparse
# import numpy as np
# from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# import cv2
# import torch
#
# # 数据集类别名
# names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # 使用单个检测层
# target_layers = ['model_17_cv3', 'model_20_cv3', 'model_23_cv3']
#
# # Arguments
# parser = argparse.ArgumentParser()
# parser.add_argument('--model-path', type=str, default='runs/train/exp487/weights/best.pt',
#                     help='Path to the model')
# parser.add_argument('--img-path', type=str, default='hotimage/10013.jpg', help='input image path')
# parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# parser.add_argument('--img-size', type=int, default=640 * 2, help="input image size")
# parser.add_argument('--target-layer', type=str, default='model_17_cv3',
#                     help='The layer hierarchical address to which gradcam will applied')
# parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# parser.add_argument('--no_text_box', action='store_true',
#                     help='do not show label and box on the heatmap')
# parser.add_argument('--heatmap-threshold', type=float, default=0.5,
#                     help='Threshold for heatmap to show only significant regions (0-1)')
# parser.add_argument('--heatmap-alpha', type=float, default=0.7,
#                     help='Transparency of heatmap overlay (0-1)')
# parser.add_argument('--min-heatmap-intensity', type=float, default=0.2,
#                     help='Minimum intensity for heatmap to be visible (0-1)')
# args = parser.parse_args()
#
#
# def get_res_img(masks, boxes, res_img, threshold=0.5, alpha=0.7):
#     """
#     只在检测框内部显示热力图，保持背景原样
#     :param masks: Grad-CAM生成的热力图掩码列表
#     :param boxes: YOLO检测框 [N,4] (x1,y1,x2,y2)
#     :param res_img: 原始图像 [H,W,3]
#     :param threshold: 热力图显示阈值
#     :param alpha: 热力图透明度
#     :return: 混合后的图像和热力图
#     """
#     # 初始化结果图像
#     result = (res_img / 255).astype(np.float32)
#     combined_heatmap = np.zeros_like(result)
#
#     # 确保boxes是numpy数组
#     boxes = boxes[0].cpu().numpy() if isinstance(boxes, list) else boxes.cpu().numpy()
#
#     # 对每个检测目标处理
#     for i, (mask, box) in enumerate(zip(masks, boxes)):
#         # 转换为numpy并归一化
#         mask_np = mask.squeeze().cpu().numpy()
#         mask_np = (mask_np - mask_np.min()) / (mask_np.max() - mask_np.min() + 1e-8)
#
#         # 获取检测框区域
#         x1, y1, x2, y2 = map(int, box)
#         roi_mask = np.zeros_like(mask_np)
#         roi_mask[y1:y2, x1:x2] = mask_np[y1:y2, x1:x2]
#
#         # 应用阈值
#         roi_mask = np.where(roi_mask > threshold, roi_mask, 0)
#
#         # 生成热力图
#         roi_heatmap = cv2.applyColorMap((roi_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
#         roi_heatmap = cv2.cvtColor(roi_heatmap, cv2.COLOR_BGR2RGB) / 255.0
#
#         # 合并热力图
#         combined_heatmap = np.maximum(combined_heatmap, roi_heatmap)
#
#     # 创建混合掩码
#     mask = (combined_heatmap.max(axis=2) > 0).astype(np.float32)
#     mask = np.repeat(mask[..., np.newaxis], 3, axis=2)
#
#     # 混合图像
#     blended = result * (1 - mask * alpha) + combined_heatmap * mask * alpha
#
#     return np.clip(blended, 0, 1), combined_heatmap
#
# # def get_res_img(mask, res_img, threshold=0.7, alpha=0.3, min_intensity=0.1):
# #     # Convert mask to numpy and normalize to [0, 1]
# #     mask_np = mask.squeeze(0).squeeze(0).detach().cpu().numpy()  # Should be [H, W]
# #
# #     # Normalize mask to [0, 1] range
# #     normalized_mask = (mask_np - mask_np.min()) / (mask_np.max() - mask_np.min() + 1e-8)
# #
# #     # Apply threshold to get significant regions
# #     thresholded_mask = np.where(normalized_mask > threshold, normalized_mask, 0)
# #
# #     # Apply minimum intensity threshold
# #     thresholded_mask = np.where(thresholded_mask > min_intensity, thresholded_mask, 0)
# #
# #     # Convert original image to float32 (BGR format) [0,1]
# #     res_img_float = (res_img / 255).astype(np.float32)
# #
# #     # If no significant regions, return original image
# #     if np.max(thresholded_mask) <= 0:
# #         return res_img_float, np.zeros_like(res_img_float)
# #
# #     # Rescale thresholded mask to [0, 255] for colormap
# #     vis_mask = (255 * thresholded_mask).astype(np.uint8)
# #
# #     # Apply JET colormap (BGR format)
# #     heatmap = cv2.applyColorMap(vis_mask, cv2.COLORMAP_JET)
# #     heatmap_float = (heatmap / 255).astype(np.float32)
# #
# #     # Create weight mask (3 channels)
# #     weight_mask = np.repeat(thresholded_mask[..., np.newaxis], 3, axis=2) * alpha
# #
# #     # Blend only where mask is above threshold
# #     blended_img = res_img_float * (1 - weight_mask) + heatmap_float * weight_mask
# #
# #     return np.clip(blended_img, 0, 1), heatmap_float
#
# # def get_res_img(mask, res_img, threshold=0.5, alpha=0.7, min_intensity=0.2):
# #     # Convert mask to numpy and normalize to [0, 255]
# #     mask_np = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
# #
# #     # Ensure mask is single channel (H, W)
# #     if len(mask_np.shape) == 3 and mask_np.shape[2] == 1:
# #         mask_np = mask_np.squeeze(2)  # Remove single channel dimension
# #     elif len(mask_np.shape) == 3 and mask_np.shape[2] == 3:
# #         mask_np = cv2.cvtColor(mask_np, cv2.COLOR_BGR2GRAY)
# #
# #     # Normalize mask to [0, 1] range
# #     normalized_mask = mask_np.astype(np.float32) / 255.0
# #
# #     # Apply threshold to get significant regions
# #     thresholded_mask = np.where(normalized_mask > threshold, normalized_mask, 0)
# #
# #     # Apply minimum intensity threshold
# #     thresholded_mask = np.where(thresholded_mask > min_intensity, thresholded_mask, 0)
# #
# #     # Rescale to [0, 1] after thresholding
# #     if np.max(thresholded_mask) > 0:
# #         thresholded_mask = (thresholded_mask - np.min(thresholded_mask)) / (
# #                     np.max(thresholded_mask) - np.min(thresholded_mask))
# #
# #     # Apply JET colormap (BGR format)
# #     heatmap = cv2.applyColorMap((thresholded_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
# #
# #     # Convert original image to float32 (BGR format)
# #     res_img_float = (res_img / 255).astype(np.float32)
# #
# #     # Convert heatmap to float32 (BGR format)
# #     heatmap_float = (heatmap / 255).astype(np.float32)
# #
# #     # Create a weight mask with same shape as image
# #     weight_mask = np.repeat(thresholded_mask[..., np.newaxis], 3, axis=2) * alpha
# #
# #     # Blend heatmap only on significant regions
# #     blended_img = res_img_float * (1 - weight_mask) + heatmap_float * weight_mask
# #
# #     # Clip and return (BGR format)
# #     return np.clip(blended_img, 0, 1), heatmap_float
#
# def plot_one_box(x, img, color=None, label=None, line_thickness=3, alpha=0.5):
#     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
#     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
#     img = cv2.imread('temp.jpg')
#
#     # Create an overlay image for the bounding box and label
#     overlay = img.copy()
#
#     # Plots one bounding box on image img
#     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
#     color = color or [random.randint(0, 255) for _ in range(3)]
#     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
#     cv2.rectangle(overlay, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
#     if label:
#         tf = max(tl - 1, 1)  # font thickness
#         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
#         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
#         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
#         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
#         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
#         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
#         cv2.rectangle(overlay, c1, c2, color, -1, cv2.LINE_AA)  # filled
#         cv2.putText(overlay, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255],
#                     thickness=tf,
#                     lineType=cv2.LINE_AA)
#
#     # Apply the overlay with transparency
#     cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
#     return img
#
#
# def main(img_path):
#     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
#     device = args.device
#     input_size = (args.img_size, args.img_size)
#
#     # 读入图片
#     img = cv2.imread(img_path)
#     if img is None:
#         print(f"Error: Could not read image at {img_path}")
#         return
#
#     print('[INFO] Loading the model')
#     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
#     torch_img = model.preprocessing(img[..., ::-1])
#     tic = time.time()
#
#     # 初始化Grad-CAM
#     if args.method == 'gradcam':
#         saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
#     elif args.method == 'gradcampp':
#         saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)
#
#     # 获取热力图和检测结果
#     masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
#     result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
#     result = result[..., ::-1]  # convert to bgr
#
#     # 合并所有目标的热力图
#     combined_mask = torch.zeros_like(masks[0])
#     for mask in masks:
#         combined_mask = torch.max(combined_mask, mask)  # 取各位置最大值
#
#     # 生成热力图（只显示显著区域）
#     final_img, heat_map = get_res_img(masks, boxes[0], result,
#                                       threshold=args.heatmap_threshold,
#                                       alpha=args.heatmap_alpha)
#     # final_img, heat_map = get_res_img(
#     #     combined_mask,
#     #     result,
#     #     threshold=args.heatmap_threshold,
#     #     alpha=args.heatmap_alpha,
#     #     min_intensity=args.min_heatmap_intensity
#     # )
#
#     # 绘制所有检测框和标签
#     for i, bbox in enumerate(boxes[0]):
#         cls_name = class_names[0][i]
#         label = f'{cls_name} {conf[0][i]:.2f}'
#         color = colors[int(names.index(cls_name))]
#
#         # 在原图上绘制检测框和标签
#         final_img = plot_one_box(bbox, final_img,
#                                  label=label,
#                                  color=color,
#                                  line_thickness=2)
#
#         # 在热力图上绘制检测框和标签（可选）
#         heat_map_with_boxes = (heat_map * 255).astype(np.uint8)
#         heat_map_with_boxes = cv2.cvtColor(heat_map_with_boxes, cv2.COLOR_BGR2RGB)
#         heat_map_with_boxes = plot_one_box(bbox, heat_map_with_boxes,
#                                            label=label,
#                                            color=color,
#                                            line_thickness=2,
#                                            alpha=0.5)
#
#     # 保存结果
#     imgae_name = os.path.basename(img_path)
#     save_path = f'{args.output_dir}'
#     if not os.path.exists(save_path):
#         os.makedirs(save_path)
#
#     # 保存最终结果
#     output_path = f'{save_path}/{imgae_name[:-4]}_full_result.jpg'
#     cv2.imwrite(output_path, (final_img * 255).astype(np.uint8))
#     print(f'[INFO] Saved final result at: {output_path}')
#
#     # 保存带检测框的热力图
#     heatmap_with_boxes_path = f'{save_path}/{imgae_name[:-4]}_heatmap_with_boxes.jpg'
#     cv2.imwrite(heatmap_with_boxes_path, (heat_map_with_boxes * 255).astype(np.uint8))
#     print(f'[INFO] Saved heatmap with boxes at: {heatmap_with_boxes_path}')
#
#     # 可选：单独保存原始热力图
#     heatmap_path = f'{save_path}/{imgae_name[:-4]}_heatmap.jpg'
#     cv2.imwrite(heatmap_path, (heat_map * 255).astype(np.uint8))
#
#     print(f'Total time: {round(time.time() - tic, 4)} s')
#
#
# if __name__ == '__main__':
#     # 图片路径为文件夹
#     if os.path.isdir(args.img_path):
#         img_list = os.listdir(args.img_path)
#         print(img_list)
#         for item in img_list:
#             # 依次获取文件夹中的图片名，组合成图片的路径
#             main(os.path.join(args.img_path, item))
#     # 单个图片
#     else:
#         main(args.img_path)
# #
# # # import os
# # # import random
# # # import time
# # # import argparse
# # # import numpy as np
# # # from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
# # # from models.yolov5_object_detector import YOLOV5TorchObjectDetector
# # # import cv2
# # # # 数据集类别名
# # # # 数据集类别名
# # # names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']  # class names
# # # # 使用单个检测层
# # # target_layers = ['model_17_cv3', 'model_20_cv3', 'model_23_cv3']
# # #
# # # # Arguments
# # # parser = argparse.ArgumentParser()
# # # parser.add_argument('--model-path', type=str, default='runs/train/exp487/weights/best.pt',
# # #                     help='Path to the model')
# # # parser.add_argument('--img-path', type=str, default='hotimage/10013.jpg', help='input image path')
# # # parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
# # # parser.add_argument('--img-size', type=int, default=640 * 2, help="input image size")
# # # parser.add_argument('--target-layer', type=str, default='model_17_cv3',
# # #                     help='The layer hierarchical address to which gradcam will applied')
# # # parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
# # # parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
# # # parser.add_argument('--no_text_box', action='store_true',
# # #                     help='do not show label and box on the heatmap')
# # # parser.add_argument('--heatmap-threshold', type=float, default=0.3,
# # #                     help='Threshold for heatmap to show only significant regions (0-1)')
# # # parser.add_argument('--heatmap-alpha', type=float, default=0.5,
# # #                     help='Transparency of heatmap overlay (0-1)')
# # # args = parser.parse_args()
# # #
# # # def get_res_img(bbox, mask, res_img):
# # #     mask = mask.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy().astype(
# # #         np.uint8)
# # #     heatmap = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
# # #     # n_heatmat = (Box.fill_outer_box(heatmap, bbox) / 255).astype(np.float32)
# # #     n_heatmat = (heatmap / 255).astype(np.float32)
# # #     res_img = res_img / 255
# # #     res_img = cv2.add(res_img, n_heatmat)
# # #     res_img = (res_img / res_img.max())
# # #     return res_img, n_heatmat
# # #
# # #
# # # def plot_one_box(x, img, color=None, label=None, line_thickness=3):
# # #     # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
# # #     cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
# # #     img = cv2.imread('temp.jpg')
# # #
# # #     # Plots one bounding box on image img
# # #     tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
# # #     color = color or [random.randint(0, 255) for _ in range(3)]
# # #     c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
# # #     cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
# # #     if label:
# # #         tf = max(tl - 1, 1)  # font thickness
# # #         t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
# # #         outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
# # #         c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
# # #         outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
# # #         c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
# # #         c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
# # #         cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
# # #         cv2.putText(img, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf,
# # #                     lineType=cv2.LINE_AA)
# # #     return img
# # #
# # #
# # # # 检测单个图片
# # # def main(img_path):
# # #     colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
# # #     device = args.device
# # #     input_size = (args.img_size, args.img_size)
# # #     # 读入图片
# # #     img = cv2.imread(img_path)  # 读取图像格式：BGR
# # #     print('[INFO] Loading the model')
# # #     # 实例化YOLOv5模型，得到检测结果
# # #     model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
# # #     # img[..., ::-1]: BGR --> RGB
# # #     # (480, 640, 3) --> (1, 3, 480, 640)
# # #     torch_img = model.preprocessing(img[..., ::-1])
# # #     tic = time.time()
# # #     # 遍历三层检测层
# # #     for target_layer in target_layers:
# # #         # 获取grad-cam方法
# # #         if args.method == 'gradcam':
# # #             saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layer, img_size=input_size)
# # #         elif args.method == 'gradcampp':
# # #             saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layer, img_size=input_size)
# # #         masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)  # 得到预测结果
# # #         result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
# # #         result = result[..., ::-1]  # convert to bgr
# # #         # 保存设置
# # #         imgae_name = os.path.basename(img_path)  # 获取图片名
# # #         save_path = f'{args.output_dir}{imgae_name[:-4]}/{args.method}'
# # #         if not os.path.exists(save_path):
# # #             os.makedirs(save_path)
# # #         print(f'[INFO] Saving the final image at {save_path}')
# # #         # 遍历每张图片中的每个目标
# # #         for i, mask in enumerate(masks):
# # #             # 遍历图片中的每个目标
# # #             res_img = result.copy()
# # #             # 获取目标的位置和类别信息
# # #             bbox, cls_name = boxes[0][i], class_names[0][i]
# # #             label = f'{cls_name} {conf[0][i]}'  # 类别+置信分数
# # #             # 获取目标的热力图
# # #             res_img, heat_map = get_res_img(bbox, mask, res_img)
# # #             res_img = plot_one_box(bbox, res_img, label=label, color=colors[int(names.index(cls_name))],
# # #                                    line_thickness=3)
# # #             # 缩放到原图片大小
# # #             res_img = cv2.resize(res_img, dsize=(img.shape[:-1][::-1]))
# # #             output_path = f'{save_path}/{target_layer[6:8]}_{i}.jpg'
# # #             cv2.imwrite(output_path, res_img)
# # #             print(f'{target_layer[6:8]}_{i}.jpg done!!')
# # #     print(f'Total time : {round(time.time() - tic, 4)} s')
# # #
# # #
# # # if __name__ == '__main__':
# # #     # 图片路径为文件夹
# # #     if os.path.isdir(args.img_path):
# # #         img_list = os.listdir(args.img_path)
# # #         print(img_list)
# # #         for item in img_list:
# # #             # 依次获取文件夹中的图片名，组合成图片的路径
# # #             main(os.path.join(args.img_path, item))
# # #     # 单个图片
# # #     else:
# # #         main(args.img_path)
# #


import os
import random
import time
import argparse
import numpy as np
from models.gradcam import YOLOV5GradCAM, YOLOV5GradCAMPP
from models.yolov5_object_detector import YOLOV5TorchObjectDetector
import cv2
import torch

# 数据集类别名
names = ['missing_hole', 'mousebite', 'open', 'short', 'spur', 'copper']
# 使用单个检测层
target_layers = ['model_17_cv3', 'model_20_cv3', 'model_23_cv3']

# Arguments
parser = argparse.ArgumentParser()
parser.add_argument('--model-path', type=str, default='runs/train/exp117/weights/best.pt',
                    help='Path to the model')
parser.add_argument('--img-path', type=str, default='hotimages/10013.jpg', help='input image path')
parser.add_argument('--output-dir', type=str, default='output/', help='output dir')
parser.add_argument('--img-size', type=int, default=640 * 2, help="input image size")
parser.add_argument('--target-layer', type=str, default='model_17_cv3',
                    help='The layer hierarchical address to which gradcam will applied')
parser.add_argument('--method', type=str, default='gradcam', help='gradcam method')
parser.add_argument('--device', default='cuda', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
parser.add_argument('--no-text-box', action='store_true',
                    help='do not show label and box on the heatmap')
parser.add_argument('--heatmap-threshold', type=float, default=0.5,
                    help='Threshold for heatmap to show only significant regions (0-1)')
parser.add_argument('--heatmap-alpha', type=float, default=0.7,
                    help='Transparency of heatmap overlay (0-1)')
args = parser.parse_args()


def get_res_img(masks, boxes, res_img, threshold=0.5, alpha=0.7):
    """
    只在检测框内部显示热力图，保持背景原样
    :param masks: Grad-CAM生成的热力图掩码列表
    :param boxes: YOLO检测框 [N,4] (x1,y1,x2,y2)
    :param res_img: 原始图像 [H,W,3]
    :param threshold: 热力图显示阈值
    :param alpha: 热力图透明度
    :return: 混合后的图像和热力图
    """
    # 初始化结果图像
    result = (res_img / 255).astype(np.float32)
    combined_heatmap = np.zeros_like(result)

    # 转换boxes为正确格式
    if isinstance(boxes, (list, tuple)):
        if len(boxes) > 0 and isinstance(boxes[0], (list, tuple, torch.Tensor, np.ndarray)):
            boxes = boxes[0]  # 取第一个元素（假设是检测结果）

    # 确保boxes是numpy数组
    if torch.is_tensor(boxes):
        boxes = boxes.cpu().numpy()
    boxes = np.array(boxes)

    # 检查boxes维度
    if boxes.ndim == 1:
        boxes = np.expand_dims(boxes, 0)  # 如果是单框，增加一个维度

    # 对每个检测目标处理
    for i, (mask, box) in enumerate(zip(masks, boxes)):
        # 转换为numpy并归一化
        if torch.is_tensor(mask):
            mask_np = mask.squeeze().cpu().numpy()
        else:
            mask_np = mask.squeeze()

        mask_np = (mask_np - mask_np.min()) / (mask_np.max() - mask_np.min() + 1e-8)

        # 获取检测框坐标
        try:
            if len(box) >= 4:  # 确保有4个坐标值
                x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            else:
                continue  # 跳过不完整的框
        except (TypeError, IndexError):
            continue  # 跳过无效的框

        # 检查坐标有效性
        h, w = mask_np.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x1 >= x2 or y1 >= y2:
            continue  # 跳过无效的检测框

        roi_mask = np.zeros_like(mask_np)
        roi_mask[y1:y2, x1:x2] = mask_np[y1:y2, x1:x2]

        # 应用阈值
        roi_mask = np.where(roi_mask > threshold, roi_mask, 0)

        # 生成热力图
        roi_heatmap = cv2.applyColorMap((roi_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
        roi_heatmap = cv2.cvtColor(roi_heatmap, cv2.COLOR_BGR2RGB) / 255.0

        # 合并热力图
        combined_heatmap = np.maximum(combined_heatmap, roi_heatmap)

    # 创建混合掩码
    mask = (combined_heatmap.max(axis=2) > 0).astype(np.float32)
    mask = np.repeat(mask[..., np.newaxis], 3, axis=2)

    # 混合图像
    blended = result * (1 - mask * alpha) + combined_heatmap * mask * alpha

    return np.clip(blended, 0, 1), combined_heatmap

def plot_one_box(x, img, color=None, label=None, line_thickness=3, alpha=0.5):
    # this is a bug in cv2. It does not put box on a converted image from torch unless it's buffered and read again!
    cv2.imwrite('temp.jpg', (img * 255).astype(np.uint8))
    img = cv2.imread('temp.jpg')

    # Create an overlay image for the bounding box and label
    overlay = img.copy()

    # Plots one bounding box on image img
    tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line/font thickness
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(overlay, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)  # font thickness
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        outside = c1[1] - t_size[1] - 3 >= 0  # label fits outside box up
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3 if outside else c1[1] + t_size[1] + 3
        outsize_right = c2[0] - img.shape[:2][1] > 0  # label fits outside box right
        c1 = c1[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c1[0], c1[1]
        c2 = c2[0] - (c2[0] - img.shape[:2][1]) if outsize_right else c2[0], c2[1]
        cv2.rectangle(overlay, c1, c2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(overlay, label, (c1[0], c1[1] - 2 if outside else c2[1] - 2), 0, tl / 3, [225, 255, 255],
                    thickness=tf,
                    lineType=cv2.LINE_AA)

    # Apply the overlay with transparency
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return img


def main(img_path):
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]
    device = args.device
    input_size = (args.img_size, args.img_size)

    # 读入图片
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not read image at {img_path}")
        return

    print('[INFO] Loading the model')
    model = YOLOV5TorchObjectDetector(args.model_path, device, img_size=input_size, names=names)
    torch_img = model.preprocessing(img[..., ::-1])
    tic = time.time()

    # 初始化Grad-CAM
    if args.method == 'gradcam':
        saliency_method = YOLOV5GradCAM(model=model, layer_name=target_layers[0], img_size=input_size)
    elif args.method == 'gradcampp':
        saliency_method = YOLOV5GradCAMPP(model=model, layer_name=target_layers[0], img_size=input_size)

    # 获取热力图和检测结果
    masks, logits, [boxes, _, class_names, conf] = saliency_method(torch_img)
    result = torch_img.squeeze(0).mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).detach().cpu().numpy()
    result = result[..., ::-1]  # convert to bgr

    # 确保boxes是正确格式
    if isinstance(boxes[0], torch.Tensor):
        boxes_tensor = boxes[0]
    elif isinstance(boxes[0], (list, np.ndarray)):
        boxes_tensor = torch.tensor(boxes[0])
    else:
        print(f"Unexpected boxes format: {type(boxes[0])}")
        return

    final_img, heat_map = get_res_img(
        masks,
        boxes_tensor,  # 传递处理后的tensor
        result,
        threshold=args.heatmap_threshold,
        alpha=args.heatmap_alpha
    )

    # 绘制所有检测框和标签
    for i, bbox in enumerate(boxes[0]):
        cls_name = class_names[0][i]
        label = f'{cls_name} {conf[0][i]:.2f}'
        color = colors[int(names.index(cls_name))]

        # 在原图上绘制检测框和标签
        final_img = plot_one_box(bbox, final_img,
                                 label=label,
                                 color=color,
                                 line_thickness=2)

    # 保存结果
    imgae_name = os.path.basename(img_path)
    save_path = f'{args.output_dir}'
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    # 保存最终结果
    output_path = f'{save_path}/{imgae_name[:-4]}_result.jpg'
    cv2.imwrite(output_path, (final_img * 255).astype(np.uint8))
    print(f'[INFO] Saved result at: {output_path}')

    print(f'Total time: {round(time.time() - tic, 4)} s')


if __name__ == '__main__':
    # 图片路径为文件夹
    if os.path.isdir(args.img_path):
        img_list = os.listdir(args.img_path)
        print(img_list)
        for item in img_list:
            # 依次获取文件夹中的图片名，组合成图片的路径
            main(os.path.join(args.img_path, item))
    # 单个图片
    else:
        main(args.img_path)