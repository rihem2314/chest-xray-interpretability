import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from tqdm.auto import tqdm

def evaluate_model(model, loader, device):
    model.eval()
    ys, preds, probs = [], [], []
    with torch.inference_mode():
        for x, y in tqdm(loader, leave=False):
            logits = model(x.to(device))
            ys.extend(y.tolist())
            preds.extend(logits.argmax(1).cpu().tolist())
            probs.extend(logits.softmax(1)[:, 1].cpu().tolist())
    return {'y_true': np.array(ys), 'y_pred': np.array(preds), 'y_prob': np.array(probs)}

def metrics(name, result):
    y, pred, prob = (result[k] for k in ('y_true', 'y_pred', 'y_prob'))
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'Model': name, 'Accuracy': accuracy_score(y, pred),
            'Balanced Accuracy': balanced_accuracy_score(y, pred), 'ROC-AUC': roc_auc_score(y, prob),
            'Macro F1': f1_score(y, pred, average='macro'), 'Sensitivity': tp/(tp+fn),
            'Specificity': tn/(tn+fp), 'False Positives': fp, 'False Negatives': fn}
