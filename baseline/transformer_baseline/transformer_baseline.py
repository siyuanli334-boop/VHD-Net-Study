import torch
import torch.nn as nn
import torch.nn.functional as F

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

class PatchEmbed1D(nn.Module):

    def __init__(self, num_leads, patch_len, stride, dim):
        super().__init__()
        self.num_leads = num_leads
        self.patch_len = patch_len
        self.stride = stride
        self.dim = dim
        self.proj = nn.Conv1d(1, dim, kernel_size=patch_len, stride=stride)

    def forward(self, x):
        b, nl, length = x.shape
        assert nl == self.num_leads, f"expected {self.num_leads} leads, got {nl}"
        h = self.proj(x.reshape(b * nl, 1, length))
        p = h.shape[-1]
        h = h.view(b, nl, self.dim, p).permute(0, 1, 3, 2)
        return h.reshape(b, nl * p, self.dim), p

class ViT1DBaseline(nn.Module):

    def __init__(self, num_tabular_features=7, num_valves=5, num_cuts=3,
                 num_leads=12, seq_len=2500, patch_len=50, stride=50,
                 dim=192, depth=6, heads=6, mlp_ratio=4.0,
                 tab_dim=128, dropout=0.1, emb_dropout=0.1):
        super().__init__()
        assert seq_len % patch_len == 0, "seq_len 必须能被 patch_len 整除"

        self.patch_embed = PatchEmbed1D(num_leads, patch_len, stride, dim)
        n_patch = (seq_len - patch_len) // stride + 1
        self.n_patch = n_patch

        self.lead_emb = nn.Parameter(torch.zeros(1, num_leads, 1, dim))
        self.time_emb = nn.Parameter(torch.zeros(1, 1, n_patch, dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.emb_drop = nn.Dropout(emb_dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

        self.tab_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.ReLU(inplace=True),
        )
        self.ordinal_head = OrdinalValveHead(dim + tab_dim, num_valves=num_valves,
                                             num_cuts=num_cuts)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.lead_emb, std=0.02)
        nn.init.trunc_normal_(self.time_emb, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_ecg, x_tab=None, phase_mask=None):
        x = x_ecg
        if x.dim() == 4:
            x = x.squeeze(1).transpose(1, 2)

        tok, p = self.patch_embed(x.float())
        b = tok.shape[0]
        nl = self.lead_emb.shape[1]
        tok = tok.view(b, nl, p, -1)
        tok = tok + self.lead_emb + self.time_emb
        tok = tok.reshape(b, nl * p, -1)

        tok = torch.cat([self.cls_token.expand(b, -1, -1), tok], dim=1)
        tok = self.emb_drop(tok)

        h = self.norm(self.encoder(tok)[:, 0])
        t = self.tab_encoder(x_tab.float())
        return self.ordinal_head(torch.cat([h, t], dim=1))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    model = ViT1DBaseline()
    ecg = torch.randn(2, 12, 2500)
    tabular = torch.randn(2, 7)
    logits = model(ecg, tabular, phase_mask=torch.zeros(2, 4, 2500))
    print(f"ECG: {tuple(ecg.shape)}")
    print(f"Tabular: {tuple(tabular.shape)}")
    print(f"Patches per lead: {model.n_patch} | tokens: {12 * model.n_patch} (+1 cls)")
    print(f"Output: {tuple(logits.shape)}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"  patch_embed {sum(p.numel() for p in model.patch_embed.parameters()):,}"
          f" | pos_emb {model.lead_emb.numel() + model.time_emb.numel() + model.cls_token.numel():,}"
          f" | encoder {sum(p.numel() for p in model.encoder.parameters()):,}"
          f" | tab {sum(p.numel() for p in model.tab_encoder.parameters()):,}"
          f" | head {sum(p.numel() for p in model.ordinal_head.parameters()):,}")
