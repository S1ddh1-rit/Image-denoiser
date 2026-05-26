import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_metric

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# =======================================================
# MODELS
# =======================================================
class SimpleCNN(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, channels, 3, padding=1),
        )
    def forward(self, x):
        return self.net(x)

class DnCNN(nn.Module):
    # 46 layers; 3*15 and 1
    # uses resnet concept (forward)
    def __init__(self, depth=17, n_feat=64, channels=1):
        super().__init__()
        layers = [nn.Conv2d(channels, n_feat, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(n_feat, n_feat, 3, padding=1))
            layers.append(nn.BatchNorm2d(n_feat))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv2d(n_feat, channels, 3, padding=1))
        self.dncnn = nn.Sequential(*layers)
    def forward(self, x):
        noise = self.dncnn(x)
        return x - noise

class Autoencoder(nn.Module):
    def __init__(self, channels=1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, channels, 2, stride=2), nn.Sigmoid()
        )
    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# =======================================================
# NOISE FUNCTIONS
# =======================================================
def add_gaussian_noise(img, sigma=0.1):
    noise = torch.randn_like(img) * sigma
    return (img + noise).clamp(0, 1)

def add_salt_pepper_noise(img, amount=0.02, salt_vs_pepper=0.5):
    noisy = img.clone()
    N, C, H, W = noisy.shape
    num_noise = int(amount * H * W)
    for c in range(C):
        ys = torch.randint(0, H, (num_noise,))
        xs = torch.randint(0, W, (num_noise,))
        noisy[0, c, ys, xs] = 1.0 if random.random() < salt_vs_pepper else 0.0
    return noisy

def add_mixed_noise(img):
    return add_gaussian_noise(img) if random.random() < 0.5 else add_salt_pepper_noise(img)

# =======================================================
# METRICS
# =======================================================
def psnr(pred, target, eps=1e-8):
    mse = torch.mean((pred - target) ** 2)
    return 20 * torch.log10(1.0 / torch.sqrt(mse + eps))

def ssim(pred, tgt):
    pred_np = pred.detach().cpu().numpy()[0]
    tgt_np  = tgt.detach().cpu().numpy()[0]

    if pred_np.shape[0] > 1:
        pred_np = np.transpose(pred_np, (1, 2, 0))
        tgt_np  = np.transpose(tgt_np, (1, 2, 0))
        channel_axis = -1
    else:
        pred_np = pred_np[0]
        tgt_np  = tgt_np[0]
        channel_axis = None

    H, W = pred_np.shape[:2]
    win = min(7, H, W)
    if win % 2 == 0: win -= 1

    return ssim_metric(pred_np, tgt_np, data_range=1.0, win_size=win, channel_axis=channel_axis)

# =======================================================
# RANDOM TESTING & COMPARISON
# =======================================================
def random_test_image(models, names, test_ds, device):
    idx = random.randint(0, len(test_ds)-1)
    img, _ = test_ds[idx]
    img = img.to(device).unsqueeze(0)
    noisy = add_mixed_noise(img)

    plt.figure(figsize=(15,5))
    orig_np = img.squeeze().cpu().numpy()
    if orig_np.ndim == 3: orig_np = np.transpose(orig_np, (1,2,0))
    plt.subplot(1,len(models)+2,1)
    plt.imshow(orig_np, cmap="gray" if orig_np.ndim==2 else None)
    plt.title("Original"); plt.axis("off")

    noisy_np = noisy.squeeze().cpu().numpy()
    if noisy_np.ndim == 3: noisy_np = np.transpose(noisy_np, (1,2,0))
    plt.subplot(1,len(models)+2,2)
    plt.imshow(noisy_np, cmap="gray" if noisy_np.ndim==2 else None)
    plt.title("Noisy"); plt.axis("off")

    for i, (model, name) in enumerate(zip(models, names)):
        with torch.no_grad():
            den = model(noisy).clamp(0,1)
        den_np = den.squeeze().cpu().numpy()
        if den_np.ndim == 3: den_np = np.transpose(den_np,(1,2,0))
        plt.subplot(1,len(models)+2,i+3)
        plt.imshow(den_np, cmap="gray" if den_np.ndim==2 else None)
        plt.title(name); plt.axis("off")
    plt.show()

# =======================================================
# TRAINING FUNCTION
# =======================================================
def train(model_type="cnn", dataset="mnist", device="cpu", epochs=5):
    # Dataset
    if dataset=="mnist":
        channels=1
        transform=transforms.ToTensor()
        train_ds = datasets.MNIST(root="data", train=True, download=True, transform=transform)
        test_ds  = datasets.MNIST(root="data", train=False, download=True, transform=transform)
    else:
        channels=3
        transform=transforms.ToTensor()
        train_ds = datasets.CIFAR10(root="data", train=True, download=True, transform=transform)
        test_ds  = datasets.CIFAR10(root="data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=16, shuffle=False)

    # Model selection
    if model_type=="cnn": model = SimpleCNN(channels).to(device)
    elif model_type=="dncnn": model = DnCNN(channels=channels).to(device)
    else: model = Autoencoder(channels=channels).to(device)

    os.makedirs("saved_models", exist_ok=True)
    model_path = f"saved_models/{model_type}_{dataset}.pth"

    # Load if exists
    if os.path.exists(model_path):
        print(f"Loading saved {model_type} model...")
        model.load_state_dict(torch.load(model_path, map_location=device))
        return model, test_ds

    # Training
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    best_psnr = -999

    for epoch in range(1, epochs+1):
        model.train()
        epoch_loss = 0
        for img, _ in tqdm(train_loader):
            img = img.to(device)
            noisy = add_mixed_noise(img)
            optimizer.zero_grad()
            out = model(noisy)
            loss = loss_fn(out,img)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)

        # Validation
        model.eval()
        psnr_list, ssim_list = [], []
        with torch.no_grad():
            for img, _ in test_loader:
                img = img.to(device)
                noisy = add_mixed_noise(img)
                out = model(noisy).clamp(0,1)
                psnr_list.append(psnr(out,img).item())
                ssim_list.append(ssim(out,img))
        mean_psnr = np.mean(psnr_list)
        mean_ssim = np.mean(ssim_list)
        print(f"{model_type.upper()} | Epoch {epoch} | Loss={avg_loss:.4f} PSNR={mean_psnr:.2f} SSIM={mean_ssim:.3f}")

        if mean_psnr > best_psnr:
            best_psnr = mean_psnr
            torch.save(model.state_dict(), model_path)

    print(f"Training finished. Saved model to {model_path}")
    return model, test_ds

# =======================================================
# EVALUATION FUNCTION
# =======================================================
def evaluate_model(model, test_loader, device):
    """Compute PSNR and SSIM on the test dataset"""
    model.eval()
    psnr_list, ssim_list = [], []
    with torch.no_grad():
        for img, _ in test_loader:
            img = img.to(device)
            noisy = add_mixed_noise(img)
            out = model(noisy).clamp(0,1)
            psnr_list.append(psnr(out,img).item())
            ssim_list.append(ssim(out,img))
    mean_psnr = np.mean(psnr_list)
    mean_ssim = np.mean(ssim_list)
    return mean_psnr, mean_ssim

# =======================================================
# PLOT SAMPLE RESULTS
# =======================================================
def plot_sample_results(model, test_ds, device, n_samples=5, title="Denoising Results"):
    """Show original, noisy, and denoised images"""
    model.eval()
    plt.figure(figsize=(15, n_samples*3))
    for i in range(n_samples):
        idx = random.randint(0, len(test_ds)-1)
        img, _ = test_ds[idx]
        img = img.to(device).unsqueeze(0)
        noisy = add_mixed_noise(img)
        with torch.no_grad():
            den = model(noisy).clamp(0,1)
        
        # Convert to numpy
        img_np   = img.squeeze().cpu().numpy()
        noisy_np = noisy.squeeze().cpu().numpy()
        den_np   = den.squeeze().cpu().numpy()
        if img_np.ndim == 3:  # CIFAR case
            img_np   = np.transpose(img_np,(1,2,0))
            noisy_np = np.transpose(noisy_np,(1,2,0))
            den_np   = np.transpose(den_np,(1,2,0))
        
        # Plot
        plt.subplot(n_samples, 3, i*3 + 1)
        plt.imshow(img_np, cmap="gray" if img_np.ndim==2 else None)
        plt.title("Original"); plt.axis("off")
        
        plt.subplot(n_samples, 3, i*3 + 2)
        plt.imshow(noisy_np, cmap="gray" if noisy_np.ndim==2 else None)
        plt.title("Noisy"); plt.axis("off")
        
        plt.subplot(n_samples, 3, i*3 + 3)
        plt.imshow(den_np, cmap="gray" if den_np.ndim==2 else None)
        plt.title("Denoised"); plt.axis("off")
    
    plt.suptitle(title)
    plt.show()

# =======================================================
# MAIN SCRIPT
# =======================================================
if __name__=="__main__":
    DATASET = "cifar"  # "mnist" or "cifar"
    device = "cpu"  # or "cuda" if GPU available

    models, names = [], ["SimpleCNN","DnCNN","Autoencoder"]
    metrics = {}  # to store PSNR & SSIM

    # Train or load all models
    for mtype in ["cnn","dncnn","autoencoder"]:
        print(f"\n===== Training {mtype.upper()} =====")
        model, test_ds = train(mtype, DATASET, device)
        models.append(model)

        # Evaluate
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
        mean_psnr, mean_ssim = evaluate_model(model, test_loader, device)
        metrics[mtype] = (mean_psnr, mean_ssim)
        print(f"{mtype.upper()} | PSNR={mean_psnr:.2f} | SSIM={mean_ssim:.3f}")

    # Plot sample results for each model
    for model, name in zip(models, names):
        plot_sample_results(model, test_ds, device, n_samples=5, title=f"{name} Denoising")

    # Plot metrics comparison
    plt.figure(figsize=(8,4))
    psnr_vals = [metrics[m][0] for m in ["cnn","dncnn","autoencoder"]]
    ssim_vals = [metrics[m][1] for m in ["cnn","dncnn","autoencoder"]]

    x = np.arange(len(names))
    width = 0.35
    plt.bar(x - width/2, psnr_vals, width, label="PSNR")
    plt.bar(x + width/2, ssim_vals, width, label="SSIM")
    plt.xticks(x, names)
    plt.ylabel("Value")
    plt.title("Model Comparison")
    plt.legend()
    plt.show()


# # =======================================================
# # MAIN SCRIPT
# # =======================================================
# if __name__=="__main__":
#     DATASET = "cifar"
#     device = "cpu" 

#     models, names = [], ["SimpleCNN","DnCNN","Autoencoder"]
#     for mtype in ["cnn","dncnn","autoencoder"]:
#         print(f"\n===== Training {mtype.upper()} =====")
#         model, test_ds = train(mtype, DATASET, device)
#         models.append(model)

#     random_test_image(models, names, test_ds, device)
