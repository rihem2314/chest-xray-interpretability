from copy import deepcopy
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights

CHECKPOINTS = {'Baseline': 'resnet18_baseline.pth', 'Fine-Tuned': 'resnet18_finetuned.pth',
               'Robust Fine-Tuned': 'resnet18_robust.pth', 'Lung-Guided': 'resnet18_lung_guided.pth'}

def build_baseline():
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model

def prepare_finetuning(baseline):
    model = deepcopy(baseline)
    model.requires_grad_(False)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    return model

def load_model(path, device='cpu'):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()
