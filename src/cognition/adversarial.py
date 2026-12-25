import torch
import torch.nn.functional as F

def fgsm_attack(model, x, y, eps=0.01):
    x_adv = x.clone().detach().requires_grad_(True)
    logits = model(x_adv)
    loss = F.cross_entropy(logits, y)
    model.zero_grad()
    loss.backward()
    x_adv = x_adv + eps * x_adv.grad.sign()
    return x_adv.detach().clamp(0, 1)

def adversarial_robustness(model, x, y, eps=0.01):
    x_adv = fgsm_attack(model, x, y, eps)
    with torch.no_grad():
        pred_clean = model(x).argmax(-1)
        pred_adv = model(x_adv).argmax(-1)
    clean_acc = (pred_clean == y).float().mean().item()
    adv_acc = (pred_adv == y).float().mean().item()
    return {"clean_acc": clean_acc, "adv_acc": adv_acc, "drop": clean_acc - adv_acc}
