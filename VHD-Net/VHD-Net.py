import torch
import torch.nn as nn
import torch.nn.functional as F

class _PriorGAT(nn.Module):

    def __init__(self, d, heads=4, dropout=0.1):
        super().__init__()
        assert d % heads == 0
        self.h = heads
        self.dk = d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_l = nn.Parameter(torch.randn(heads, self.dk) * 0.02)
        self.a_r = nn.Parameter(torch.randn(heads, self.dk) * 0.02)
        self.out_proj = nn.Linear(d, d, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, H, log_prior=None):
        B, N, d = H.shape
        Wh = self.W(H).view(B, N, self.h, self.dk)
        if log_prior is None:
            eye = torch.eye(N, dtype=H.dtype, device=H.device).view(1, N, N, 1)
            attn = ((1.0 - eye) / float(N - 1)).expand(B, N, N, self.h)
        else:
            e_l = torch.einsum("bihd,hd->bih", Wh, self.a_l)
            e_r = torch.einsum("bjhd,hd->bjh", Wh, self.a_r)
            e = F.leaky_relu(e_l.unsqueeze(2) + e_r.unsqueeze(1), 0.2)
            e = e + log_prior.unsqueeze(-1)
            attn = F.softmax(e, dim=2)
            attn = self.dropout(attn)
        out = torch.einsum("bijh,bjhd->bihd", attn, Wh)
        return self.out_proj(out.reshape(B, N, d)), attn

class _DualGraphCore(nn.Module):

    def __init__(self, d=64, heads=4, dropout=0.1):
        super().__init__()
        self.d = d
        self.mlp_s = nn.Sequential(
            nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.theta_s = nn.Parameter(torch.zeros(1))
        self.log_tau_s = nn.Parameter(torch.zeros(1))
        self.mlp_c = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 1)
        )
        self.log_tau_c = nn.Parameter(torch.zeros(1))
        self.gat_s = _PriorGAT(d, heads, dropout)
        self.gat_c = _PriorGAT(d, heads, dropout)
        self.norm_s = nn.LayerNorm(d)
        self.norm_c = nn.LayerNorm(d)
        self.gate = nn.Linear(2 * d, d)

    def forward(self, H, uniform=False):
        B, N, d = H.shape
        if uniform:
            hs, _ = self.gat_s(H, None)
            hc, _ = self.gat_c(H, None)
            hs = self.norm_s(H + hs)
            hc = self.norm_c(H + hc)
        else:
            Hi = H.unsqueeze(2).expand(B, N, N, self.d)
            Hj = H.unsqueeze(1).expand(B, N, N, self.d)
            eye = torch.eye(N, dtype=torch.bool, device=H.device).view(1, N, N)

            S = F.cosine_similarity(Hi, Hj, dim=-1).clamp_min(0.0)
            R = self.mlp_s(torch.cat([Hi, Hj], dim=-1)).squeeze(-1)
            R = 0.5 * (R + R.transpose(1, 2))
            lam = torch.sigmoid(self.theta_s)
            Q = lam * S + (1.0 - lam) * torch.tanh(R)
            tau_s = self.log_tau_s.exp().clamp(min=0.1)
            A_s = F.softmax(
                (Q / tau_s).masked_fill(eye, float("-inf")), dim=-1
            )

            Z = torch.cat([(Hi - Hj).abs(), Hi * Hj, Hi - Hj], dim=-1)
            Rc = self.mlp_c(Z).squeeze(-1)
            tau_c = self.log_tau_c.exp().clamp(min=0.1)
            A_c = F.softmax(
                (Rc / tau_c).masked_fill(eye, float("-inf")), dim=-1
            )

            hs, _ = self.gat_s(H, torch.log(A_s.clamp_min(1e-6)))
            hc, _ = self.gat_c(H, torch.log(A_c.clamp_min(1e-6)))
            hs = self.norm_s(H + hs)
            hc = self.norm_c(H + hc)

        G = torch.sigmoid(self.gate(torch.cat([hs, hc], dim=-1)))
        return G * hs + (1.0 - G) * hc

class _BlockGraphAdapter(nn.Module):

    def __init__(self, channels, d=64, k=8):
        super().__init__()
        self.node_in = nn.Linear(2 * channels, d)
        self.node_out = nn.Linear(d, k)
        self.expand = nn.Linear(k, channels, bias=False)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(self, x, core, uniform=False):
        B, C, N, T = x.shape
        fm = x.mean(dim=-1)
        fx = x.amax(dim=-1)
        H = self.node_in(torch.cat([fm, fx], dim=1).transpose(1, 2))
        r = self.node_out(core(H, uniform=uniform))
        delta = self.expand(r).transpose(1, 2).unsqueeze(-1)
        delta = delta - delta.mean(dim=1, keepdim=True)
        return x + self.alpha * delta

class MultiBlockDualGraph(nn.Module):

    BLOCK_CHANNELS = {1: 32, 2: 64, 3: 64, 4: 128, 5: 128}

    def __init__(
        self,
        blocks=(1, 2, 3, 4, 5),
        num_leads=12,
        d=64,
        heads=4,
        k=8,
        dropout=0.1,
        uniform=False,
    ):
        super().__init__()
        self.num_leads = num_leads
        self.blocks = tuple(blocks)
        self.uniform = uniform
        self.core = _DualGraphCore(d=d, heads=heads, dropout=dropout)
        self.adapters = nn.ModuleDict({
            f"b{b}": _BlockGraphAdapter(self.BLOCK_CHANNELS[b], d=d, k=k)
            for b in self.blocks
        })

    def forward(self, x, block):
        assert x.shape[2] == self.num_leads, (
            f"期望 {self.num_leads} 导联维，实际 {x.shape[2]}"
        )
        key = f"b{block}"
        if key not in self.adapters:
            return x
        return self.adapters[key](x, self.core, uniform=self.uniform)

class FirstPaperTimeBranch(nn.Module):

    def __init__(
        self,
        num_leads=12,
        dropout_prob=0.5,
        dilated_tail=True,
        dual_graph_blocks=(1, 2, 3, 4, 5),
        dg_d=64,
        dg_heads=4,
        dg_k=8,
        dg_uniform=False,
    ):
        super().__init__()
        self.num_leads = num_leads
        self.dual_graph = MultiBlockDualGraph(
            blocks=dual_graph_blocks,
            num_leads=num_leads,
            d=dg_d,
            heads=dg_heads,
            k=dg_k,
            dropout=dropout_prob,
            uniform=dg_uniform,
        )

        self.conv1 = nn.Conv2d(
            1, 32, kernel_size=(1, 7), stride=(1, 1), padding=(0, 3)
        )
        self.bn1 = nn.BatchNorm2d(32)

        self.conv2a = nn.Conv2d(
            32, 64, kernel_size=(1, 5), stride=(1, 1), padding=(0, 2)
        )
        self.bn2a = nn.BatchNorm2d(64)
        self.drop2 = nn.Dropout(dropout_prob)
        self.conv2b = nn.Conv2d(
            64, 64, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)
        )
        self.maxpool1 = nn.MaxPool2d(
            kernel_size=(1, 9), stride=(1, 2), padding=(0, 4)
        )
        self.conv_short1 = nn.Conv2d(32, 64, kernel_size=1)

        self.conv3a = nn.Conv2d(
            64, 64, kernel_size=(1, 5), stride=(1, 1), padding=(0, 2)
        )
        self.bn3a = nn.BatchNorm2d(64)
        self.drop3a = nn.Dropout(dropout_prob)
        self.conv3b = nn.Conv2d(
            64, 64, kernel_size=(1, 5), stride=(1, 2), padding=(0, 2)
        )
        self.maxpool2 = nn.MaxPool2d(
            kernel_size=(1, 9), stride=(1, 2), padding=(0, 4)
        )

        d4 = 2 if dilated_tail else 1
        p4 = d4 * 2
        self.conv4a = nn.Conv2d(
            64, 128, kernel_size=(1, 5), stride=(1, 1),
            padding=(0, p4), dilation=(1, d4),
        )
        self.bn4a = nn.BatchNorm2d(128)
        self.drop4a = nn.Dropout(dropout_prob)
        self.conv4b = nn.Conv2d(
            128, 128, kernel_size=(1, 5), stride=(1, 2),
            padding=(0, p4), dilation=(1, d4),
        )
        self.maxpool3 = nn.MaxPool2d(
            kernel_size=(1, 9), stride=(1, 2), padding=(0, 4)
        )
        self.conv_short3 = nn.Conv2d(64, 128, kernel_size=1)

        d5a = 4 if dilated_tail else 1
        d5b = 8 if dilated_tail else 1
        self.conv5a = nn.Conv2d(
            128, 128, kernel_size=(1, 5), stride=(1, 1),
            padding=(0, d5a * 2), dilation=(1, d5a),
        )
        self.bn5a = nn.BatchNorm2d(128)
        self.drop5a = nn.Dropout(dropout_prob)
        self.conv5b = nn.Conv2d(
            128, 128, kernel_size=(1, 5), stride=(1, 2),
            padding=(0, d5b * 2), dilation=(1, d5b),
        )
        self.maxpool4 = nn.MaxPool2d(
            kernel_size=(1, 9), stride=(1, 2), padding=(0, 4)
        )

        self.conv_final = nn.Conv2d(128, 128, kernel_size=(num_leads, 1))
        self.bn_final = nn.BatchNorm2d(128)
        self.gap = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)

        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dual_graph(x, block=1)
        shortcut = x
        x = F.relu(self.bn2a(self.conv2a(x)))
        x = self.drop2(x)
        x = self.conv2b(x)
        x = x + self.conv_short1(self.maxpool1(shortcut))
        x = self.dual_graph(x, block=2)

        shortcut = x
        x = F.relu(self.bn3a(self.conv3a(x)))
        x = self.drop3a(x)
        x = self.conv3b(x)
        sc = self.maxpool2(shortcut)
        if sc.shape[1] != x.shape[1]:
            sc = F.pad(sc, (0, 0, 0, 0, 0, x.shape[1] - sc.shape[1]))
        x = x + sc
        x = self.dual_graph(x, block=3)

        shortcut = x
        x = F.relu(self.bn4a(self.conv4a(x)))
        x = self.drop4a(x)
        x = self.conv4b(x)
        x = x + self.conv_short3(self.maxpool3(shortcut))
        x = self.dual_graph(x, block=4)

        shortcut = x
        x = F.relu(self.bn5a(self.conv5a(x)))
        x = self.drop5a(x)
        x = self.conv5b(x)
        x = x + self.maxpool4(shortcut)
        x = self.dual_graph(x, block=5)

        x = F.relu(self.bn_final(self.conv_final(x)))
        return self.gap(x).flatten(1)

def _downsample_phase_to_stft(phase_mask_ecg, stft_len):
    B, C, L = phase_mask_ecg.shape
    k = max(1, L // stft_len)
    s = max(1, L // stft_len)
    out = F.avg_pool1d(phase_mask_ecg, kernel_size=k, stride=s)
    out = out[:, :, :stft_len]
    if out.shape[2] < stft_len:
        out = F.pad(out, (0, stft_len - out.shape[2]))
    return out.unsqueeze(2)

class STFTSpectralBranch(nn.Module):

    def __init__(
        self,
        in_channels=12,
        d_inner=64,
        output_dim=128,
        seq_len=2500,
        sr=250,
        window_size=128,
        hop_size=32,
        n_fft=None,
        mag_scale=0.1,
        use_phase=True,
        n_phases=4,
    ):
        super().__init__()
        self.d_inner = d_inner
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.sr = sr
        self.window_size = window_size
        self.hop_size = hop_size
        self.n_fft = n_fft or window_size
        self.mag_scale = mag_scale
        self.use_phase = use_phase
        self.n_phases = n_phases

        self.register_buffer(
            "window", torch.hann_window(window_size, periodic=False),
            persistent=False,
        )
        self.freq_expand = nn.Conv2d(
            in_channels, 2 * d_inner // 4, kernel_size=1, bias=False
        )
        self.mix_real = nn.Conv2d(
            2 * d_inner // 4, d_inner, kernel_size=1, bias=True
        )
        self.mix_imag = nn.Conv2d(
            2 * d_inner // 4, d_inner, kernel_size=1, bias=True
        )
        self.se_fc = nn.Sequential(
            nn.Linear(d_inner, d_inner // 4),
            nn.ReLU(inplace=True),
            nn.Linear(d_inner // 4, d_inner),
            nn.Sigmoid(),
        )

        self.freq_conv_stack = nn.ModuleList()
        for kf, kt in [(5, 3), (5, 3), (3, 3), (3, 3), (3, 3), (3, 3)]:
            self.freq_conv_stack.append(nn.Conv2d(
                d_inner, d_inner, kernel_size=(kf, kt),
                padding=(kf // 2, kt // 2), groups=d_inner, bias=True,
            ))

        self.per_phase_dim = 2 * d_inner
        if self.use_phase:
            self.concat_dim = self.n_phases * self.per_phase_dim
            self.phase_fusion_norm = nn.LayerNorm(self.concat_dim)
            self.out_proj = nn.Linear(self.concat_dim, output_dim)
        else:
            self.feat_norm = nn.LayerNorm(self.per_phase_dim)
            self.out_proj = nn.Linear(self.per_phase_dim, output_dim)
        self.dropout = nn.Dropout(0.5)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if isinstance(m, nn.Linear) and m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _run_dw_conv(self, x_mag):
        for conv_layer in self.freq_conv_stack:
            x_mag = x_mag + conv_layer(x_mag)
        return x_mag

    def forward(self, x, phase_mask=None):
        B, D, L = x.shape
        x_stfts = []
        for lead in range(D):
            x_stfts.append(torch.stft(
                x[:, lead, :],
                n_fft=self.n_fft,
                hop_length=self.hop_size,
                win_length=self.window_size,
                window=self.window,
                center=True,
                normalized=False,
                onesided=True,
                return_complex=True,
            ))
        x_ft = torch.stack(x_stfts, dim=1).to(torch.complex64)

        mag = torch.abs(x_ft) * self.mag_scale
        x_ft = torch.polar(mag, torch.angle(x_ft))
        x_ft = torch.complex(
            self.freq_expand(x_ft.real), self.freq_expand(x_ft.imag)
        )
        mix_real = self.mix_real(x_ft.real) - self.mix_imag(x_ft.imag)
        mix_imag = self.mix_real(x_ft.imag) + self.mix_imag(x_ft.real)
        x_ft = torch.complex(mix_real, mix_imag)

        mag = torch.abs(x_ft)
        scale = self.se_fc(mag.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        x_ft = x_ft * scale
        x_mag = torch.abs(x_ft)
        T_frames = x_mag.shape[-1]

        if self.use_phase and phase_mask is not None:
            phase_stft = _downsample_phase_to_stft(phase_mask, T_frames)
            phase_feats = []
            for ph in range(self.n_phases):
                pm = phase_stft[:, ph:ph + 1, :, :]
                phase_map = self._run_dw_conv(x_mag * pm)
                pgap = phase_map.mean(dim=(-2, -1))
                pgmp = phase_map.amax(dim=(-2, -1))
                phase_feats.append(torch.cat([pgap, pgmp], dim=-1))
            x_feat = torch.cat(phase_feats, dim=-1)
            x_feat = self.phase_fusion_norm(x_feat)
        else:
            x_mag = self._run_dw_conv(x_mag)
            x_feat = torch.cat([
                x_mag.mean(dim=(-2, -1)), x_mag.amax(dim=(-2, -1))
            ], dim=-1)
            x_feat = self.feat_norm(x_feat)

        return self.dropout(self.out_proj(x_feat))

class OrdinalValveHead(nn.Module):

    def __init__(self, in_features, num_valves=5, num_cuts=3):
        super().__init__()
        assert num_cuts >= 2
        self.num_valves = num_valves
        self.num_cuts = num_cuts
        self.score = nn.Linear(in_features, num_valves)
        self.cut_bias = nn.Parameter(torch.zeros(num_valves, 1))
        self.cut_gap = nn.Parameter(torch.zeros(num_valves, num_cuts - 1))
        nn.init.normal_(self.cut_bias, std=0.1)

    def forward(self, h):
        s = self.score(h)
        gaps = F.softplus(self.cut_gap)
        b_first = self.cut_bias
        b_rest = b_first - torch.cumsum(gaps, dim=1)
        biases = torch.cat([b_first, b_rest], dim=1)
        return s.unsqueeze(-1) + biases.unsqueeze(0)

class ValveNetFirstPaper(nn.Module):

    def __init__(
        self,
        num_tabular_features=7,
        in_channels=12,
        num_classes=5,
        dropout_prob=0.5,
        input_len=2500,
        dg_blocks=(1, 2, 3, 4, 5),
        dg_d=64,
        dg_heads=4,
        dg_k=8,
        dg_uniform=False,
    ):
        super().__init__()
        self.num_tabular_features = num_tabular_features
        self.in_channels = in_channels
        self.input_len = input_len

        self.time_branch = FirstPaperTimeBranch(
            num_leads=in_channels,
            dropout_prob=dropout_prob,
            dual_graph_blocks=dg_blocks,
            dg_d=dg_d,
            dg_heads=dg_heads,
            dg_k=dg_k,
            dg_uniform=dg_uniform,
        )
        self.spectral_branch = STFTSpectralBranch(
            in_channels=in_channels,
            d_inner=64,
            output_dim=128,
            seq_len=input_len,
            window_size=128,
            hop_size=32,
        )
        self.spectral_align = nn.Identity()

        self.fusion_feature_dim = 128
        self.tabular_align = nn.Linear(
            num_tabular_features, self.fusion_feature_dim
        )
        self.token_norm = nn.LayerNorm(self.fusion_feature_dim)
        fusion_encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.fusion_feature_dim,
            nhead=4,
            dim_feedforward=512,
            dropout=dropout_prob,
            batch_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(
            fusion_encoder_layer, num_layers=1
        )
        self.final_dropout = nn.Dropout(p=dropout_prob)
        self.ordinal_head = OrdinalValveHead(
            self.fusion_feature_dim * 3,
            num_valves=num_classes,
            num_cuts=3,
        )

    def forward(self, x_ecg, x_tab, phase_mask=None):
        cnn_feat = self.time_branch(x_ecg)
        spectral_feat = self.spectral_branch(x_ecg, phase_mask=phase_mask)
        tab_feat = self.tabular_align(x_tab)
        tokens = torch.stack(
            [cnn_feat, spectral_feat, tab_feat], dim=1
        )
        tokens = self.token_norm(tokens)
        attended = self.fusion_transformer(tokens)
        combined = self.final_dropout(attended.flatten(1))
        return self.ordinal_head(combined)

if __name__ == "__main__":
    model = ValveNetFirstPaper()
    ecg = torch.randn(2, 12, 2500)
    tabular = torch.randn(2, 7)
    phase = torch.rand(2, 4, 2500)
    logits = model(ecg, tabular, phase)
    print(f"ECG: {tuple(ecg.shape)}")
    print(f"Tabular: {tuple(tabular.shape)}")
    print(f"Output: {tuple(logits.shape)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
