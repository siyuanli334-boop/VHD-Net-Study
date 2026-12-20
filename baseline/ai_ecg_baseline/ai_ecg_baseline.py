import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualUnit(nn.Module):

    def __init__(self, n_samples_in, n_samples_out, n_filters_in, n_filters_out,
                 kernel_size=17, dropout_rate=0.2):
        super().__init__()
        self.downsample = n_samples_in // n_samples_out
        self.kernel_size = kernel_size
        self.dropout_rate = dropout_rate

        self.conv1 = nn.Conv1d(n_filters_in, n_filters_out, kernel_size,
                               padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(n_filters_out)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.conv2 = nn.Conv1d(n_filters_out, n_filters_out, kernel_size,
                               stride=self.downsample, padding=kernel_size // 2,
                               bias=False)
        self.skip_pool = (nn.MaxPool1d(self.downsample, stride=self.downsample)
                          if self.downsample > 1 else None)
        self.skip_conv = (nn.Conv1d(n_filters_in, n_filters_out, 1, bias=False)
                          if n_filters_in != n_filters_out else None)
        self.bn2 = nn.BatchNorm1d(n_filters_out)
        self.dropout2 = nn.Dropout(dropout_rate)

    def forward(self, x, y):
        y_skip = y
        if self.skip_pool is not None:
            y_skip = self.skip_pool(y_skip)
        if self.skip_conv is not None:
            y_skip = self.skip_conv(y_skip)

        x = F.relu(self.bn1(self.conv1(x)))
        if self.dropout_rate > 0:
            x = self.dropout1(x)
        x = self.conv2(x)

        if x.shape[2] != y_skip.shape[2]:
            min_len = min(x.shape[2], y_skip.shape[2])
            x, y_skip = x[:, :, :min_len], y_skip[:, :, :min_len]
        x = x + y_skip
        y = x

        x = F.relu(self.bn2(x))
        if self.dropout_rate > 0:
            x = self.dropout2(x)
        return x, y

class ResNet1d(nn.Module):

    def __init__(self, n_classes=5, input_len=2500, kernel_size=16, dropout_rate=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(12, 64, kernel_size, padding=kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.res1 = ResidualUnit(4096, 1024, 64, 128, kernel_size, dropout_rate)
        self.res2 = ResidualUnit(1024, 256, 128, 196, kernel_size, dropout_rate)
        self.res3 = ResidualUnit(256, 64, 196, 256, kernel_size, dropout_rate)
        self.res4 = ResidualUnit(64, 16, 256, 320, kernel_size, dropout_rate)
        self.flatten = nn.Flatten()
        self.dense = nn.Linear(self._infer_feat_dim(input_len), n_classes)

    def _infer_feat_dim(self, input_len):
        with torch.no_grad():
            x = F.relu(self.bn1(self.conv1(torch.zeros(1, 12, input_len))))
            y = x
            x, y = self.res1(x, y)
            x, y = self.res2(x, y)
            x, y = self.res3(x, y)
            x, y = self.res4(x, y)
            return int(self.flatten(x).shape[1])

    def forward_features(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        y = x
        x, y = self.res1(x, y)
        x, y = self.res2(x, y)
        x, y = self.res3(x, y)
        x, y = self.res4(x, y)
        return self.flatten(x)

class OrdinalValveHead(nn.Module):

    def __init__(self, in_features, num_valves=5, num_cuts=3):
        super().__init__()
        self.num_valves = num_valves
        self.num_cuts = num_cuts
        self.score = nn.Linear(in_features, num_valves)
        self.cut_bias = nn.Parameter(torch.zeros(num_valves, 1))
        self.cut_gap = nn.Parameter(torch.zeros(num_valves, num_cuts - 1))
        nn.init.normal_(self.cut_bias, std=0.1)

    def forward(self, h):
        s = self.score(h)
        gaps = F.softplus(self.cut_gap)
        b_rest = self.cut_bias - torch.cumsum(gaps, dim=1)
        biases = torch.cat([self.cut_bias, b_rest], dim=1)
        return s.unsqueeze(-1) + biases.unsqueeze(0)

class EuoBaseline(nn.Module):

    def __init__(self, num_tabular_features=7, num_valves=5, num_cuts=3,
                 tab_align_dim=128, input_len=2500, dropout=0.2):
        super().__init__()
        self.backbone = ResNet1d(n_classes=num_valves, input_len=input_len,
                                 dropout_rate=dropout)
        self.feat_dim = int(self.backbone.dense.in_features)
        self.backbone.dense = nn.Identity()
        self.tab_align = nn.Linear(num_tabular_features, tab_align_dim)
        self.ordinal_head = OrdinalValveHead(
            self.feat_dim + tab_align_dim,
            num_valves=num_valves,
            num_cuts=num_cuts,
        )

    def forward(self, x_ecg, x_tab):
        x = x_ecg[:, 0].transpose(1, 2).contiguous()
        h = self.backbone.forward_features(x)
        h = torch.cat([h, self.tab_align(x_tab)], dim=1)
        return self.ordinal_head(h)

if __name__ == "__main__":
    model = EuoBaseline()
    ecg = torch.randn(2, 1, 2500, 12)
    tabular = torch.randn(2, 7)
    logits = model(ecg, tabular)
    print(f"ECG: {tuple(ecg.shape)}")
    print(f"Tabular: {tuple(tabular.shape)}")
    print(f"Backbone feature: {model.feat_dim} | tab align: {model.tab_align.out_features}")
    print(f"Output: {tuple(logits.shape)}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  conv1+bn1 {sum(p.numel() for p in (list(model.backbone.conv1.parameters()) + list(model.backbone.bn1.parameters()))):,}"
          f" | res1 {sum(p.numel() for p in model.backbone.res1.parameters()):,}"
          f" | res2 {sum(p.numel() for p in model.backbone.res2.parameters()):,}"
          f" | res3 {sum(p.numel() for p in model.backbone.res3.parameters()):,}"
          f" | res4 {sum(p.numel() for p in model.backbone.res4.parameters()):,}"
          f" | tab_align {sum(p.numel() for p in model.tab_align.parameters()):,}"
          f" | head {sum(p.numel() for p in model.ordinal_head.parameters()):,}")
