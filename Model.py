import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchinfo
import matplotlib.pyplot as plt
import h5py
import numpy as np
from random import sample
import os
from Essentials import BeamDataset,BeamLoss
# ===============================
# Device
# ===============================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# ===============================
# Building Blocks
# ===============================

class DilatedResBlock(nn.Module):
    """
    Two dilated Conv1d branches (different dilation rates) fused with a residual.
    Captures both local and wider angular context in a single block.
    """
    def __init__(self, channels, dilation):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3,
                      padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3,
                      padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.branch(x))


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention.
    Lets the network re-weight feature maps globally (across all 180 angles).
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),       # Global average over 180 angles
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.GELU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: (B, C, L)
        w = self.gate(x).unsqueeze(-1)    # (B, C, 1)
        return x * w


class MultiScaleFusion(nn.Module):
    """
    Parallel convolutions with kernel sizes 3, 7, 15 to capture
    fine peak detail, mid-range sidelobes, and broad angular structure.
    Outputs are concatenated then projected back.
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 3
        self.k3  = nn.Conv1d(in_ch, mid,      kernel_size=3,  padding=1)
        self.k7  = nn.Conv1d(in_ch, mid,      kernel_size=7,  padding=3)
        self.k15 = nn.Conv1d(in_ch, out_ch - 2*mid, kernel_size=15, padding=7)
        self.proj = nn.Sequential(
            nn.BatchNorm1d(out_ch),
            nn.GELU()
        )

    def forward(self, x):
        return self.proj(torch.cat([self.k3(x), self.k7(x), self.k15(x)], dim=1))


# ===============================
# Main Model: BeamNet
# ===============================
class BeamNet(nn.Module):
    """
    Multi-scale dilated CNN with channel attention for beamformer
    power spectrum refinement.

    Input  : (B, 1, 180)  — normalized MVDR power spectrum
    Output : (B, 1, 180)  — refined sparse target (peaks at source angles)

    Design rationale:
      1. Multi-scale entry captures peaks, sidelobes, and background in parallel.
      2. Dilated residual blocks (dilation 1,2,4,8,16) give a receptive field
         of ~120 angles without downsampling — important because a sidelobe
         at +30° influences the mainlobe estimate.
      3. Channel attention re-weights feature channels after every two blocks,
         allowing the network to focus on the most discriminative patterns.
      4. Sigmoid output constrains predictions to [0,1], matching the
         binary-like sparse target.
    """
    def __init__(self, base_ch=64):
        super().__init__()

        # ---- Entry: multi-scale feature extraction ----
        self.entry = MultiScaleFusion(1, base_ch)

        # ---- Encoder: progressively wider receptive field ----
        self.enc1 = DilatedResBlock(base_ch, dilation=1)
        self.enc2 = DilatedResBlock(base_ch, dilation=2)
        self.attn1 = ChannelAttention(base_ch)

        self.enc3 = DilatedResBlock(base_ch, dilation=4)
        self.enc4 = DilatedResBlock(base_ch, dilation=8)
        self.attn2 = ChannelAttention(base_ch)

        self.enc5 = DilatedResBlock(base_ch, dilation=16)
        self.enc6 = DilatedResBlock(base_ch, dilation=1)   # close-range refinement
        self.attn3 = ChannelAttention(base_ch)

        # ---- Output head ----
        self.head = nn.Sequential(
            nn.Conv1d(base_ch, base_ch // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(base_ch // 2, 1, kernel_size=1),
            nn.Sigmoid()          # target is in [0,1]
        )

        self._init_weights()

    def forward(self, x):
        z = self.entry(x)

        z = self.enc1(z)
        z = self.enc2(z)
        z = self.attn1(z)

        z = self.enc3(z)
        z = self.enc4(z)
        z = self.attn2(z)

        z = self.enc5(z)
        z = self.enc6(z)
        z = self.attn3(z)

        return self.head(z)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


# ===============================
# Snapshot-Aware Model: BeamNetSnap
# ===============================
class BeamNetSnap(nn.Module):
    """
    Multi-scale dilated CNN with channel attention for beamformer
    power spectrum refinement over multiple snapshots.

    Input  : (B, 1, 180*Nsnap) or (B, Nsnap, 180)  — flattened or stacked MVDR power spectrums
    Output : (B, 1, 180)  — refined sparse target based on the latest snapshot
    """
    def __init__(self, n_snap=5, base_ch=64):
        super().__init__()
        self.n_snap = n_snap

        # ---- Entry: multi-scale feature extraction across snapshots ----
        self.entry = MultiScaleFusion(n_snap, base_ch)

        # ---- Encoder: progressively wider receptive field ----
        self.enc1 = DilatedResBlock(base_ch, dilation=1)
        self.enc2 = DilatedResBlock(base_ch, dilation=2)
        self.attn1 = ChannelAttention(base_ch)

        self.enc3 = DilatedResBlock(base_ch, dilation=4)
        self.enc4 = DilatedResBlock(base_ch, dilation=8)
        self.attn2 = ChannelAttention(base_ch)

        self.enc5 = DilatedResBlock(base_ch, dilation=16)
        self.enc6 = DilatedResBlock(base_ch, dilation=1)   # close-range refinement
        self.attn3 = ChannelAttention(base_ch)

        # ---- Output head ----
        self.head = nn.Sequential(
            nn.Conv1d(base_ch, base_ch // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(base_ch // 2, 1, kernel_size=1),
            nn.Sigmoid()          # target is in [0,1]
        )

        self._init_weights()

    def forward(self, x):
        # Handle flattened or (1, L) inputs from dataset
        if x.dim() == 2:
            # (B, 180*Nsnap) -> (B, Nsnap, 180)
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == 1:
            # (B, 1, 180*Nsnap) -> (B, Nsnap, 180)
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == self.n_snap:
            # already (B, Nsnap, 180)
            pass
        else:
            raise ValueError(f"Unexpected input shape for BeamNetSnap: {x.shape}")

        z = self.entry(x)

        z = self.enc1(z)
        z = self.enc2(z)
        z = self.attn1(z)

        z = self.enc3(z)
        z = self.enc4(z)
        z = self.attn2(z)

        z = self.enc5(z)
        z = self.enc6(z)
        z = self.attn3(z)

        return self.head(z)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


# ===============================
# Spatio-Temporal 2D CNN: BeamNetSeq2D
# ===============================
class BeamNetSeq2D(nn.Module):
    """
    Spatio-Temporal 2D CNN designed for Nsnap >= 10.
    Treats the input as a 2D image (Time x Space), using 2D convolutions
    to track target trajectories organically without squashing time immediately.
    """
    def __init__(self, n_snap=10, base_ch=32):
        super().__init__()
        self.n_snap = n_snap
        
        # 2D Convolutions processing Time and Space simultaneously
        self.conv2d = nn.Sequential(
            # Input: (B, 1, Time, 180)
            nn.Conv2d(1, base_ch, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(base_ch),
            nn.GELU(),
            
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=(3, 5), padding=(1, 2)),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
            
            # Reduce the time dimension gradually
            nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=(3, 3), padding=(0, 1)),
            nn.BatchNorm2d(base_ch * 2),
            nn.GELU(),
        )
        
        # Collapse the remaining time dimension to 1
        self.time_pool = nn.AdaptiveAvgPool2d((1, 180))
        
        # 1D Convs for final spatial refinement
        self.spatial_refinement = nn.Sequential(
            nn.Conv1d(base_ch * 2, base_ch * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_ch * 2),
            nn.GELU(),
            nn.Conv1d(base_ch * 2, base_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(base_ch),
            nn.GELU(),
            nn.Conv1d(base_ch, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        self._init_weights()

    def forward(self, x):
        if x.dim() == 2:
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == 1:
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == self.n_snap:
            pass
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")
            
        # Reshape to 2D image format: (B, Channels=1, Time=Nsnap, Space=180)
        x = x.unsqueeze(1)
        
        # Spatio-Temporal 2D processing
        z = self.conv2d(x)
        
        # Collapse Time dimension: (B, C, Time', 180) -> (B, C, 1, 180)
        z = self.time_pool(z)
        
        # Squeeze Time dimension: (B, C, 1, 180) -> (B, C, 180)
        z = z.squeeze(2)
        
        # Final spatial refinement and prediction -> (B, 1, 180)
        return self.spatial_refinement(z)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


# ===============================
# Sequence LSTM Model: BeamNetLSTM
# ===============================
class BeamNetLSTM(nn.Module):
    """
    CNN + LSTM architecture designed for Nsnap >= 10.
    A 1D CNN extracts spatial features from each snapshot independently.
    Then an LSTM processes the sequence of features over time to predict the final target.
    """
    def __init__(self, n_snap=10, cnn_ch=32, lstm_hidden=128):
        super().__init__()
        self.n_snap = n_snap
        
        # Shared spatial feature extractor (applied to each snapshot independently)
        self.spatial_cnn = nn.Sequential(
            nn.Conv1d(1, cnn_ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(cnn_ch),
            nn.GELU(),
            nn.Conv1d(cnn_ch, cnn_ch, kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_ch),
            nn.GELU(),
            nn.MaxPool1d(2) # Output: (B, cnn_ch, 90)
        )
        
        # LSTM processes the sequence of spatial features
        self.lstm = nn.LSTM(
            input_size=cnn_ch * 90, 
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=False # Predict based on past/current, not future
        )
        
        # Decoder reconstructs the 180-angle target from the LSTM's final state
        self.decoder = nn.Sequential(
            nn.Linear(lstm_hidden, 256),
            nn.GELU(),
            nn.Linear(256, 180),
            nn.Sigmoid()
        )
        
        self._init_weights()
        
    def forward(self, x):
        if x.dim() == 2:
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == 1:
            B = x.size(0)
            x = x.view(B, self.n_snap, 180)
        elif x.dim() == 3 and x.size(1) == self.n_snap:
            B = x.size(0)
        else:
            raise ValueError(f"Unexpected input shape: {x.shape}")
            
        # x is (B, Time, 180)
        # Reshape to (B * Time, 1, 180) to process all snapshots in parallel through CNN
        x_flat = x.view(B * self.n_snap, 1, 180)
        
        spatial_features = self.spatial_cnn(x_flat) # (B*Time, cnn_ch, 90)
        
        # Flatten spatial dimensions for LSTM: (B*Time, cnn_ch * 90)
        spatial_features = spatial_features.view(B * self.n_snap, -1)
        
        # Reshape back to Sequence: (Batch, Time, Features)
        seq_features = spatial_features.view(B, self.n_snap, -1)
        
        # Pass through LSTM
        # lstm_out: (B, Time, Hidden)
        lstm_out, (hn, cn) = self.lstm(seq_features)
        
        # We only care about the very last time step's output to predict the current target
        latest_state = lstm_out[:, -1, :] # (B, Hidden)
        
        # Decode back to 180 spatial angles
        out = self.decoder(latest_state) # (B, 180)
        
        # Reshape to match target (B, 1, 180)
        return out.unsqueeze(1)
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

