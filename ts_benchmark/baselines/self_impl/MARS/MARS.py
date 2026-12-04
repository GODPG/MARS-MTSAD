import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
import os
from sklearn.preprocessing import StandardScaler
from ts_benchmark.baselines.self_impl.MARS.MARS_model import Model


class SafeConfig:
    def __init__(self, kwargs):
        self.__dict__.update(kwargs)
        self.c_in = kwargs.get('c_in') or kwargs.get('feature_dim') or kwargs.get('enc_in') or 1
        self.c_out = self.c_in
    
        self.seq_len = kwargs.get('seq_len') or kwargs.get('input_chunk_length') or 100
        self.epochs = kwargs.get('epochs') or kwargs.get('num_epochs') or 15
        self.top_k = kwargs.get('top_k', 4)

    def __getattr__(self, name):
        return None


class MARS(nn.Module):
    def __init__(self, **kwargs):
        super(MARS, self).__init__()
        self.configs = SafeConfig(kwargs)
        self.scaler = StandardScaler()
        self.model = Model(self.configs)
        self.top_k = self.configs.top_k

    def forward(self, x):
        return self.model(x)

    def fit(self, train_data, train_label=None):

        if hasattr(train_data, 'to_numpy'):
            data = train_data.to_numpy()
        else:
            data = np.array(train_data)
            
        data = self.scaler.fit_transform(data)
        data = np.clip(data, -15.0, 15.0)
        dynamic_c_in = data.shape[1] 
        self.configs.c_in = dynamic_c_in
        self.configs.c_out = dynamic_c_in
        self.model = Model(self.configs)
        self.top_k = self.configs.top_k

        save_dir = "./checkpoints/MARS"
        save_path = os.path.join(save_dir, f"mars_res_weights_dim{dynamic_c_in}.pth")
         

        self.model.train()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        seq_len = getattr(self.configs, 'seq_len', 100)
        windows = []
        for i in range(len(data) - seq_len + 1):
            windows.append(data[i : i + seq_len])
        windows = np.array(windows)
        
        tensor_x = torch.tensor(windows, dtype=torch.float32)
        dataset = TensorDataset(tensor_x)
        
        batch_size = getattr(self.configs, 'batch_size', 32)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        lr = getattr(self.configs, 'lr', 1e-3)
        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.HuberLoss()   
        epochs = getattr(self.configs, 'epochs', 15)
        os.makedirs(save_dir, exist_ok=True)

        step_count = 0  
        for epoch in range(epochs):
            total_loss = 0
            pbar = tqdm(loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=True)
            
            for batch_x in pbar:
                batch_x = batch_x[0].to(device) 
                optimizer.zero_grad()
                outputs = self.forward(batch_x) 
                loss = criterion(outputs, batch_x)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix({'loss': f"{loss.item():.6f}"})
                step_count += 1
                
            avg_loss = total_loss / len(loader)
            current_lr = optimizer.param_groups[0]['lr']
            
        torch.save(self.model.state_dict(), save_path)

        return self


    def detect_score(self, test_data):
        self.model.eval()
        device = next(self.model.parameters()).device
        if hasattr(test_data, 'to_numpy'):
            data = test_data.to_numpy()
        else:
            data = np.array(test_data)

        data = self.scaler.transform(data)
        data = np.clip(data, -15.0, 15.0)
        if self.configs.c_in != data.shape[1]:
            self.configs.c_in = data.shape[1]
            self.configs.c_out = data.shape[1]
            self.model = Model(self.configs)

            save_path = f"./checkpoints/MARS/mars_res_weights_dim{data.shape[1]}.pth"
            if os.path.exists(save_path):
                self.model.load_state_dict(torch.load(save_path, map_location=device))
        
        self.model.to(device)
        seq_len = getattr(self.configs, 'seq_len', 100)
        if len(data) <= seq_len:
            return np.zeros(len(data))

        windows = []
        for i in range(len(data) - seq_len + 1):
            windows.append(data[i : i + seq_len])
        windows = np.array(windows)
        
        tensor_x = torch.tensor(windows, dtype=torch.float32)
        dataset = TensorDataset(tensor_x)
        batch_size = getattr(self.configs, 'batch_size', 64)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        scores = []
        with torch.no_grad():
            for batch_x in loader:
                batch_x = batch_x[0].to(device)
                reconstruction = self.model(batch_x)
                
                x_input_local = batch_x[:, -4:, :]
                x_rec_local = reconstruction[:, -4:, :]
                
                sq_err_local = torch.pow(x_input_local - x_rec_local, 2)
                sq_err_stable_step = torch.mean(sq_err_local, dim=1)
                
                actual_k = min(self.top_k, sq_err_stable_step.shape[1])
                topk_err, _ = torch.topk(sq_err_stable_step, k=actual_k, dim=1)
                
                final_score = torch.mean(topk_err, dim=1)
                scores.extend(final_score.cpu().numpy())
                
        pad_len = len(data) - len(scores)
        if pad_len > 0:
            pad_scores = [scores[0]] * pad_len if len(scores) > 0 else [0] * pad_len
            full_scores = np.array(pad_scores + scores)
        else:
            full_scores = np.array(scores)
        return full_scores, full_scores

    def detect_label(self, test_data):
        scores_tuple = self.detect_score(test_data)
        scores = scores_tuple[0] if isinstance(scores_tuple, tuple) else scores_tuple
        anomaly_ratio = getattr(self.configs, 'anomaly_ratio', None) 
        if anomaly_ratio is None:
            anomaly_ratio = [0.1, 0.5, 1.0, 2, 3, 5.0, 10.0, 15, 20, 25]
        if not isinstance(anomaly_ratio, list):
            anomaly_ratio = [anomaly_ratio]

        preds = {}
        for ratio in anomaly_ratio:
            threshold = np.percentile(scores, 100 - ratio)
            preds[ratio] = (scores > threshold).astype(int)
            
        return preds, scores