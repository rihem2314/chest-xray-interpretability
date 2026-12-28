import random
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from tqdm.auto import tqdm

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False

def run_epoch(model, loader, device, optimizer=None, fine_tune=False):
    training = optimizer is not None
    model.eval()
    if training:
        model.fc.train()
        if fine_tune:
            model.layer4.train()
    criterion = nn.CrossEntropyLoss()
    total = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(training):
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total += labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            loss_sum += loss.item() * labels.numel()
    if total == 0:
        raise ValueError('Empty loader')
    return loss_sum / total, correct / total

def fit(model, train_loader, val_loader, device, epochs=3, fine_tune=True):
    model.to(device)
    groups = [{'params': model.fc.parameters(), 'lr': 1e-3}]
    if fine_tune:
        groups.insert(0, {'params': model.layer4.parameters(), 'lr': 1e-4})
    optimizer = Adam(groups)
    history = {k: [] for k in ('train_loss', 'train_acc', 'val_loss', 'val_acc')}
    best_loss = float('inf')
    best_state = deepcopy(model.state_dict())
    for epoch in range(epochs):
        tl, ta = run_epoch(model, train_loader, device, optimizer, fine_tune)
        vl, va = run_epoch(model, val_loader, device)
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        if vl < best_loss:
            best_loss, best_state = vl, deepcopy(model.state_dict())
        print(f'Epoch {epoch+1}/{epochs}: train loss {tl:.4f}, acc {ta:.4f}; val loss {vl:.4f}, acc {va:.4f}')
    model.load_state_dict(best_state)
    return model.eval(), history
