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

class BasicBlock1D(nn.Module):

    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class ResNet34Baseline(nn.Module):

    def __init__(self, num_tabular_features=7, num_valves=5, num_cuts=3,
                 tab_dim=128, dropout=0.2, num_leads=12, layers=(3, 4, 6, 3)):
        super().__init__()
        self.inplanes = 64
        self.layers = list(layers)

        self.conv1 = nn.Conv1d(num_leads, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, self.layers[0], stride=1)
        self.layer2 = self._make_layer(128, self.layers[1], stride=2)
        self.layer3 = self._make_layer(256, self.layers[2], stride=2)
        self.layer4 = self._make_layer(512, self.layers[3], stride=2)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)

        self.tab_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, tab_dim),
            nn.LayerNorm(tab_dim),
            nn.ReLU(inplace=True),
        )
        self.ordinal_head = OrdinalValveHead(512 + tab_dim, num_valves=num_valves,
                                             num_cuts=num_cuts)
        self._init_weights()

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        blocks_list = [BasicBlock1D(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        for _ in range(1, blocks):
            blocks_list.append(BasicBlock1D(self.inplanes, planes))
        return nn.Sequential(*blocks_list)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x_ecg, x_tab=None, phase_mask=None):
        x = x_ecg
        if x.dim() == 4:
            x = x.squeeze(1).transpose(1, 2)
        h = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.dropout(self.gap(h).flatten(1))
        t = self.tab_encoder(x_tab.float())
        return self.ordinal_head(torch.cat([h, t], dim=1))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    model = ResNet34Baseline()
    ecg = torch.randn(2, 12, 2500)
    tabular = torch.randn(2, 7)
    logits = model(ecg, tabular, phase_mask=torch.zeros(2, 4, 2500))
    print(f"ECG: {tuple(ecg.shape)}")
    print(f"Tabular: {tuple(tabular.shape)}")
    print(f"Output: {tuple(logits.shape)}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"  stem {sum(p.numel() for p in [model.conv1.weight, model.bn1.weight, model.bn1.bias]):,}"
          f" | layer1 {sum(p.numel() for p in model.layer1.parameters()):,}"
          f" | layer2 {sum(p.numel() for p in model.layer2.parameters()):,}"
          f" | layer3 {sum(p.numel() for p in model.layer3.parameters()):,}"
          f" | layer4 {sum(p.numel() for p in model.layer4.parameters()):,}"
          f" | tab {sum(p.numel() for p in model.tab_encoder.parameters()):,}"
          f" | head {sum(p.numel() for p in model.ordinal_head.parameters()):,}")
