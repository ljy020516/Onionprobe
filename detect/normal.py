import os
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

import os
import json
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pickle
from scipy.stats import wasserstein_distance
import matplotlib.pyplot as plt

class NormalDataset(Dataset):
    def __init__(self, data_dir, cache_dir="data_cache", force_reload=False):
        self.cache_path = os.path.join(cache_dir, "normal_wgan.npz")
        self.scaler_path = os.path.join(cache_dir, "normal_scalers.pkl")
        os.makedirs(cache_dir, exist_ok=True)
        
        if not force_reload and os.path.exists(self.cache_path) and os.path.exists(self.scaler_path):
            print("Loading cached dataset...")
            data = np.load(self.cache_path)
            self.set_features = data['set']
            self.time_features = data['time']
            self.bw_features = data['bandwidth']
            with open(self.scaler_path, "rb") as f:
                self.scalers = pickle.load(f)
        else:
            print("Processing raw JSON files...")
            self.set_features, self.time_features, self.bw_features = self._load_data(data_dir)
            self._fit_and_transform()
            print("Saving cache...")
            np.savez_compressed(self.cache_path, 
                                set=self.set_features, 
                                time=self.time_features, 
                                bandwidth=self.bw_features)
            with open(self.scaler_path, "wb") as f:
                pickle.dump(self.scalers, f)
        
        print(f"Loaded {len(self.set_features)} normal samples.")
        
    def _load_data(self, data_dir):
        files = glob.glob(os.path.join(data_dir, "*.json"))
        set_list, time_list, bw_list = [], [], []
        # For professional validation, limit samples if too huge, but let's load all normal
        for f in tqdm(files, desc="Reading JSONs"):
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    content = json.load(file)
                for item in content:
                    if item.get('label') == 0: # Normal sample
                        set_list.append(item['set_feature'])
                        time_list.append(item['time_feature'])
                        bw_list.append(item['bandwidth_feature'])
            except Exception as e:
                print(f"Error reading {f}: {e}")
                
        return np.array(set_list, dtype=np.float32), \
               np.array(time_list, dtype=np.float32), \
               np.array(bw_list, dtype=np.float32)
               
    def _scale(self, data, feature_range=(-1, 1)):
        # Calculate min and max over the batch dimension
        min_val = data.min(axis=0, keepdims=True)
        max_val = data.max(axis=0, keepdims=True)
        scale = max_val - min_val
        scale[scale == 0] = 1.0
        
        data_std = (data - min_val) / scale
        data_scaled = data_std * (feature_range[1] - feature_range[0]) + feature_range[0]
        return data_scaled, {'min': min_val, 'max': max_val}

    def _fit_and_transform(self):
        print("Scaling features to [-1, 1]...")
        self.set_features, set_params = self._scale(self.set_features)
        
        B, T1, T2 = self.time_features.shape
        time_flat = self.time_features.reshape(B, -1)
        time_flat, time_params = self._scale(time_flat)
        self.time_features = time_flat.reshape(B, T1, T2)
        
        B, B1, B2 = self.bw_features.shape
        bw_flat = self.bw_features.reshape(B, -1)
        bw_flat, bw_params = self._scale(bw_flat)
        self.bw_features = bw_flat.reshape(B, B1, B2)
        
        self.scalers = {
            'set': set_params,
            'time': time_params,
            'bw': bw_params
        }

    def __len__(self):
        return len(self.set_features)

    def __getitem__(self, idx):
        return {
            'set_feature': torch.tensor(self.set_features[idx]),
            'time_feature': torch.tensor(self.time_features[idx]),
            'bandwidth_feature': torch.tensor(self.bw_features[idx])
        }

class Generator(nn.Module):
    """Generator model mapping latent vector to features"""
    def __init__(self, latent_dim=128):
        super(Generator, self).__init__()
        self.latent_dim = latent_dim
        
        self.set_head = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 15),
            nn.Tanh()
        )
        
        self.time_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 3*6),
            nn.Unflatten(1, (3, 6)),
            nn.Tanh()
        )
        
        self.bandwidth_head = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 2048),
            nn.ReLU(),
            nn.Linear(2048, 720*18),
            nn.Unflatten(1, (720, 18)),
            nn.Tanh()
        )

    def forward(self, z):
        set_feat = self.set_head(z)
        time_feat = self.time_head(z)
        bandwidth_feat = self.bandwidth_head(z)
        return {
            'set_feature': set_feat,
            'time_feature': time_feat,
            'bandwidth_feature': bandwidth_feat
        }

class Critic(nn.Module):
    """Critic model for WGAN-GP (No BatchNorm allowed)"""
    def __init__(self):
        super(Critic, self).__init__()
        
        self.set_encoder = nn.Sequential(
            nn.Linear(15, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2)
        )
        
        self.time_encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(18, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2)
        )
        
        # bandwidth is (B, 720, 18), transposed to (B, 18, 720) for Conv1d
        self.bandwidth_encoder = nn.Sequential(
            nn.Conv1d(18, 64, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2)
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64 + 256, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, features):
        s = self.set_encoder(features['set_feature'])
        t = self.time_encoder(features['time_feature'])
        b = features['bandwidth_feature'].transpose(1, 2)
        b = self.bandwidth_encoder(b)
        
        merged = torch.cat([s, t, b], dim=1)
        return self.fusion(merged)

def compute_gradient_penalty(critic, real_samples, fake_samples, device):
    batch_size = real_samples['set_feature'].size(0)
    alpha = torch.rand(batch_size, 1).to(device)
    
    interpolates = {}
    for key in real_samples:
        alpha_view = alpha.view(-1, *[1]*(real_samples[key].dim()-1))
        interp = (alpha_view * real_samples[key] + (1 - alpha_view) * fake_samples[key]).requires_grad_(True)
        interpolates[key] = interp
        
    d_interpolates = critic(interpolates)
    fake = torch.ones(batch_size, 1).to(device)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=list(interpolates.values()),
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    
    grad_concat = torch.cat([g.reshape(g.size(0), -1) for g in gradients], dim=1)
    gradient_penalty = ((grad_concat.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def calculate_metrics(real_data, fake_data, num_samples=1000):
    """Calculate professional metrics: 1-Wasserstein distance for marginals"""
    # Use subset for speed
    n = min(num_samples, real_data.shape[0], fake_data.shape[0])
    idx_r = np.random.choice(real_data.shape[0], n, replace=False)
    idx_f = np.random.choice(fake_data.shape[0], n, replace=False)
    
    r_sub = real_data[idx_r].reshape(n, -1)
    f_sub = fake_data[idx_f].reshape(n, -1)
    
    w_dists = []
    # Compute feature-wise Wasserstein distance
    for i in range(r_sub.shape[1]):
        dist = wasserstein_distance(r_sub[:, i], f_sub[:, i])
        w_dists.append(dist)
        
    return np.mean(w_dists)

def train_wgan_gp():
    data_dir = os.path.join(BASE_DIR, "adversarial_learning/feature_2024_2025")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Hyperparameters
    latent_dim = 128
    batch_size = 256
    n_epochs = 1000
    n_critic = 5
    lambda_gp = 10
    lr = 1e-4
    b1 = 0.0
    b2 = 0.9
    
    # Data
    dataset = NormalDataset(data_dir, force_reload=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    
    # Models
    generator = Generator(latent_dim=latent_dim).to(device)
    critic = Critic().to(device)
    
    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(b1, b2))
    optimizer_C = optim.Adam(critic.parameters(), lr=lr, betas=(b1, b2))
    
    # Logging
    history = {'D_loss': [], 'G_loss': [], 'W_dist': []}
    os.makedirs("saved_models", exist_ok=True)
    best_w_dist = float('inf')
    
    for epoch in range(n_epochs):
        for i, real_samples in enumerate(tqdm(dataloader, desc=f"Epoch {epoch+1}/{n_epochs}")):
            # Move to device
            for k in real_samples:
                real_samples[k] = real_samples[k].to(device)
                
            cur_batch_size = real_samples['set_feature'].size(0)
            
            # ---------------------
            #  Train Critic
            # ---------------------
            for _ in range(n_critic):
                optimizer_C.zero_grad()
                
                z = torch.randn(cur_batch_size, latent_dim).to(device)
                fake_samples = generator(z)
                
                real_validity = critic(real_samples)
                fake_validity = critic(fake_samples)
                
                gp = compute_gradient_penalty(critic, real_samples, fake_samples, device)
                
                # Adversarial loss
                d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gp
                d_loss.backward()
                optimizer_C.step()
                
            # ---------------------
            #  Train Generator
            # ---------------------
            optimizer_G.zero_grad()
            
            z = torch.randn(cur_batch_size, latent_dim).to(device)
            fake_samples = generator(z)
            fake_validity = critic(fake_samples)
            
            g_loss = -torch.mean(fake_validity)
            g_loss.backward()
            optimizer_G.step()
            
        # ---------------------
        #  Validation & Logs
        # ---------------------
        history['D_loss'].append(d_loss.item())
        history['G_loss'].append(g_loss.item())
        
        print(f"[Epoch {epoch+1}/{n_epochs}] [D loss: {d_loss.item():.4f}] [G loss: {g_loss.item():.4f}]")
        
        if (epoch + 1) % 5 == 0:
            generator.eval()
            with torch.no_grad():
                z_val = torch.randn(1000, latent_dim).to(device)
                gen_val = generator(z_val)
                # Extract and flatten all three features
                gen_set = gen_val['set_feature'].cpu().numpy()
                gen_time = gen_val['time_feature'].cpu().numpy().reshape(1000, -1)
                gen_bw = gen_val['bandwidth_feature'].cpu().numpy().reshape(1000, -1)
                
                # Get random real samples for comparison
                idx = np.random.choice(len(dataset), 1000, replace=False)
                real_set = dataset.set_features[idx]
                real_time = dataset.time_features[idx].reshape(1000, -1)
                real_bw = dataset.bw_features[idx].reshape(1000, -1)
                
                # Calculate Wasserstein distance for each feature type
                w_dist_set = calculate_metrics(real_set, gen_set)
                w_dist_time = calculate_metrics(real_time, gen_time)
                
                # 带宽特征维度极高 (12960)，为了避免严重拖慢训练速度，随机抽取 500 个维度进行近似评估
                n_bw_dims = gen_bw.shape[1]
                bw_sample_cols = np.random.choice(n_bw_dims, 500, replace=False)
                w_dist_bw = calculate_metrics(real_bw[:, bw_sample_cols], gen_bw[:, bw_sample_cols])
                
                w_dist_avg = (w_dist_set + w_dist_time + w_dist_bw) / 3.0
                
                print(f"--> Professional Metric: W-Dist [Set: {w_dist_set:.4f} | Time: {w_dist_time:.4f} | BW (sampled): {w_dist_bw:.4f} | Avg: {w_dist_avg:.4f}]")
                history['W_dist'].append(w_dist_avg)
                
                # 自动保存最佳模型
                if w_dist_avg < best_w_dist:
                    best_w_dist = w_dist_avg
                    torch.save(generator.state_dict(), "saved_models/best_normal_generator.pth")
                    torch.save(critic.state_dict(), "saved_models/best_normal_critic.pth")
                    print(f"    [*] New best normal model saved with W-Dist: {best_w_dist:.4f}")
            generator.train()
            
            # 依然保留定期的检查点
            if (epoch + 1) % 50 == 0:
                torch.save(generator.state_dict(), f"saved_models/normal_generator_epoch_{epoch+1}.pth")

    # ---------------------
    #  Plot Metrics
    # ---------------------
    print("Training finished. Plotting metrics...")
    epochs_d_g = np.arange(1, n_epochs + 1)
    epochs_w = np.arange(5, n_epochs + 1, 5)
    
    plt.figure(figsize=(15, 5))
    
    # D Loss Plot
    plt.subplot(1, 3, 1)
    plt.plot(epochs_d_g, history['D_loss'], label='Critic (D) Loss', color='blue')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Critic Loss over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # G Loss Plot
    plt.subplot(1, 3, 2)
    plt.plot(epochs_d_g, history['G_loss'], label='Generator (G) Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Generator Loss over Time')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # W-Dist Plot
    plt.subplot(1, 3, 3)
    plt.plot(epochs_w, history['W_dist'], label='Mean W-Distance (Avg)', color='green', marker='o', markersize=4)
    plt.xlabel('Epochs')
    plt.ylabel('Wasserstein Distance')
    plt.title('Professional Metric: W-Distance')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plot_path = "normal_metrics_plot.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Metrics plot saved to {plot_path}")

if __name__ == "__main__":
    train_wgan_gp()
