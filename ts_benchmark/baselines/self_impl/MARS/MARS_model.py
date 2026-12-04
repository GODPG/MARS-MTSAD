import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

class MoEFeatureExtractor(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        
        self.mamba_fwd = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.mamba_bwd = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2)
        self.mamba_fusion = nn.Linear(d_model * 2, d_model)
        
        self.expert_micro = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=3, padding=1, padding_mode='replicate', groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        )
        
        self.expert_meso = nn.Sequential(
            nn.Conv1d(d_model, d_model * 2, kernel_size=7, padding=3, padding_mode='replicate', groups=d_model),
            nn.GELU(),
            nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        )
        
        self.router = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3)  
        )

    def forward(self, x):
        x_norm = self.norm(x)
        routing_weights = F.softmax(self.router(x_norm), dim=-1)
        weight_micro = routing_weights[..., 0:1]
        weight_meso  = routing_weights[..., 1:2]
        weight_macro = routing_weights[..., 2:3]
        
        out_fwd = self.mamba_fwd(x_norm)
        x_norm_flipped = torch.flip(x_norm, dims=[1]).contiguous()
        out_bwd = self.mamba_bwd(x_norm_flipped)
        out_bwd = torch.flip(out_bwd, dims=[1]).contiguous()
        out_macro = self.mamba_fusion(torch.cat([out_fwd, out_bwd], dim=-1))
        
        x_conv = x_norm.permute(0, 2, 1).contiguous() 
        out_micro = self.expert_micro(x_conv).permute(0, 2, 1).contiguous() 
        out_meso = self.expert_meso(x_conv).permute(0, 2, 1).contiguous()  
        
        out_fused = (
            (weight_micro * out_micro) + 
            (weight_meso * out_meso) + 
            (weight_macro * out_macro)
        )
        return out_fused


class DynamicGraphFusion(nn.Module):
    def __init__(self, d_model=64, top_k=3):
        super().__init__()
        self.d_model = d_model
        self.top_k = top_k
        self.attention_weight = nn.Linear(d_model * 2, 1)
        self.global_update = nn.Linear(d_model, d_model)

    def forward(self, node_features):
        Z = torch.stack(node_features, dim=0) 
        N, B, D = Z.shape
        
        Z_b = Z.permute(1, 0, 2) # [B, N, D]
        Z_i = Z_b.unsqueeze(2).expand(B, N, N, D)
        Z_j = Z_b.unsqueeze(1).expand(B, N, N, D)
        concat_feat = torch.cat([Z_i, Z_j], dim=-1) 
        
        attn_scores = self.attention_weight(concat_feat).squeeze(-1) 
        attn_scores = F.leaky_relu(attn_scores, negative_slope=0.2)
        attn_scores = torch.nan_to_num(attn_scores, nan=0.0, posinf=10.0, neginf=-10.0)
        
        if self.top_k < N:
            mask = torch.zeros_like(attn_scores, dtype=torch.bool)
            topk_indices = torch.topk(attn_scores, self.top_k, dim=-1).indices
            mask.scatter_(-1, topk_indices, True)
            attn_scores = attn_scores.masked_fill(~mask, -1e4)
            
        A_global = F.softmax(attn_scores, dim=-1)
        A_global = torch.nan_to_num(A_global, nan=1.0/N) 
        
        fused_features = []
        for i in range(N):
            weights_i = A_global[:, i, :]
            aggregated_i = torch.bmm(weights_i.unsqueeze(1), Z_b).squeeze(1)
            fused_features.append(self.global_update(aggregated_i))
            
        return fused_features, A_global


class DepthMambaResidual(nn.Module):
    def __init__(self, d_model, d_state=8):
        super().__init__()
        self.safe_seq_len = 4  
        self.depth_mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=4, 
            expand=1  
        )

    def forward(self, history_states):
        if len(history_states) == 1:
            return history_states[0]
            
        stacked = torch.stack(history_states, dim=0) 
        Depth, B, L, D = stacked.shape

        x_depth_seq = stacked.permute(1, 2, 0, 3).reshape(B * L, Depth, D)

        if Depth < self.safe_seq_len:
            pad_len = self.safe_seq_len - Depth
            x_depth_seq = F.pad(x_depth_seq, (0, 0, 0, pad_len))

        out = self.depth_mamba(x_depth_seq)
        latest_residual = out[:, Depth - 1, :].view(B, L, D)
        return latest_residual
        
class MARS_Model(nn.Module):
    def __init__(self, node_names, input_dim=1, d_model=64, num_blocks=2, top_k=4):
        super().__init__()
        self.node_names = [str(n) for n in node_names]
        
        self.input_projs = nn.ModuleDict({
            name: nn.Linear(input_dim, d_model) for name in self.node_names
        })
        
        self.blocks = nn.ModuleList([MoEFeatureExtractor(d_model) for _ in range(num_blocks)])
        self.graph_fusion = DynamicGraphFusion(d_model=d_model, top_k=top_k)
        
        self.mamba_res_manager = DepthMambaResidual(d_model=d_model)
        
        self.output_projs = nn.ModuleDict({
            name: nn.Linear(d_model, input_dim) for name in self.node_names
        })

    def forward(self, x_dict):
        h_dict = {name: self.input_projs[name](x_dict[name]) for name in self.node_names}
        history_dict = {name: [h_dict[name]] for name in self.node_names}
        
        for block in self.blocks:
            f_x_dict = {name: block(h_dict[name]) for name in self.node_names}
            
            z_i_list = [f_x_dict[name][:, -1, :] for name in self.node_names]
            fused_z_list, A_global = self.graph_fusion(z_i_list)
            for i, name in enumerate(self.node_names):
                f_x_dict[name][:, -1, :] = f_x_dict[name][:, -1, :] + fused_z_list[i]
                
            for name in self.node_names:
                mamba_residual = self.mamba_res_manager(history_dict[name])
                h_next = mamba_residual + f_x_dict[name]
                h_dict[name] = h_next
                history_dict[name].append(h_next)
                
        reconstructions = {name: self.output_projs[name](h_dict[name]) for name in self.node_names}
        return reconstructions, A_global, None


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.c_in = configs.c_in  
        self.node_names = [str(i) for i in range(self.c_in)]
        
        d_model = getattr(configs, 'd_model', 64)
        num_blocks = getattr(configs, 'e_layers', 3) 
        top_k = getattr(configs, 'top_k', 4)

        self.master = MARS_Model(
            node_names=self.node_names,
            input_dim=1,
            d_model=d_model,
            num_blocks=num_blocks,
            top_k=top_k
        )

    def forward(self, x):
        B, L, N = x.shape
        x_dict = {str(i): x[:, :, i:i+1] for i in range(N)}
        
        if self.training:
            corrupted_dict = {}
            for name in self.node_names:
                v = x_dict[name]
                mask = (torch.rand_like(v) < 0.15)
                noise = torch.randn_like(v) * 0.2
                corrupted = v + noise
                corrupted[mask] = 0.0 
                corrupted_dict[name] = corrupted
            inputs = corrupted_dict
        else:
            inputs = x_dict
            
        reconstructions_dict, _, _ = self.master(inputs)
        
        out_list = [reconstructions_dict[str(i)] for i in range(N)]
        out = torch.cat(out_list, dim=-1)
        
        return out


    