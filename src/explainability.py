import numpy as np
import torch
import torch.nn.functional as F
from .datasets import MEAN, STD

def gradcam(model, image, target_class=None):
    model.eval()
    device = next(model.parameters()).device
    activations = []
    handle = model.layer4[-1].register_forward_hook(lambda m, i, o: activations.append(o))
    try:
        with torch.enable_grad():
            x = image.unsqueeze(0).to(device).detach().requires_grad_(True)
            logits = model(x)
            c = logits.argmax(1).item() if target_class is None else int(target_class)
            a = activations[0]
            gradients = torch.autograd.grad(logits[0, c], a)[0]
            cam = (gradients.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, size=image.shape[-2:], mode='bilinear', align_corners=False)
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam[0, 0].detach().cpu()
    finally:
        handle.remove()

def grayscale_rgb(image):
    gray = (image[0].detach().cpu() * STD[0] + MEAN[0]).clamp(0, 1)
    return gray.unsqueeze(-1).repeat(1, 1, 3).numpy()

def make_predictor(model):
    device = next(model.parameters()).device
    model.eval()
    def predict(images):
        x = torch.as_tensor(np.asarray(images), dtype=torch.float32).permute(0, 3, 1, 2)
        x = (x - torch.tensor(MEAN).view(1,3,1,1)) / torch.tensor(STD).view(1,3,1,1)
        with torch.inference_mode():
            return model(x.to(device)).softmax(1).cpu().numpy()
    return predict

def explain_lime(model, rgb, target=1, num_samples=500):
    from lime import lime_image
    from skimage.segmentation import slic
    explainer = lime_image.LimeImageExplainer(random_state=42)
    return explainer.explain_instance(rgb, make_predictor(model), labels=(target,), top_labels=None,
        hide_color=None, num_samples=num_samples, batch_size=16,
        segmentation_fn=lambda im: slic(im, n_segments=50, compactness=10, start_label=0))

def explain_shap(model, rgb, target=1, max_evals=1000):
    import cv2  # import before SHAP to avoid cached optional-dependency failure
    import shap
    masker = shap.maskers.Image('blur(32,32)', rgb.shape)
    explainer = shap.Explainer(make_predictor(model), masker, algorithm='partition', output_names=['NORMAL','PNEUMONIA'])
    return explainer(rgb[None], max_evals=max_evals, batch_size=16, outputs=[target])
