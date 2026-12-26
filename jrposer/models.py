"""HAR/JRE BiLSTMs and a lightweight diagonal state-space pose estimator."""
import torch
from torch import nn
from .checkpoints import trusted_load


class TemporalBiLSTM(nn.Module):
    def __init__(self, inputs, outputs, hidden=512, layers=2, activation="relu"):
        super().__init__()
        if activation not in ("relu", "sigmoid"):
            raise ValueError("Unsupported temporal activation")
        self.dropout = nn.Dropout(0.0)
        self.fc_1 = nn.Linear(inputs, hidden)
        self.act_func = nn.ReLU(inplace=True) if activation == "relu" else nn.Sigmoid()
        self.lstm = nn.LSTM(hidden, hidden, layers, batch_first=True, bidirectional=True)
        self.h_0 = nn.Parameter(torch.zeros(layers * 2, 1, hidden), requires_grad=False)
        self.c_0 = nn.Parameter(torch.zeros(layers * 2, 1, hidden), requires_grad=False)
        self.fc_2 = nn.Linear(hidden * 2, outputs)

    def forward(self, x):
        x = self.act_func(self.dropout(self.fc_1(x)))
        state = (self.h_0.repeat(1, x.shape[0], 1), self.c_0.repeat(1, x.shape[0], 1))
        return self.fc_2(self.lstm(x, state)[0])


class TinyMambaBlock(nn.Module):
    """Static learned diagonal recurrence; not the selective Mamba algorithm."""
    def __init__(self, hidden, kernel_size=3):
        super().__init__()
        self.in_proj = nn.Linear(hidden, 2 * hidden)
        self.dw_conv = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size - 1, groups=hidden)
        self.a = nn.Parameter(torch.zeros(hidden))
        self.b = nn.Parameter(torch.ones(hidden))
        self.c = nn.Parameter(torch.ones(hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(0.0)
        self.act_gate = nn.SiLU()
        self.act_out = nn.SiLU()

    def forward(self, x):
        content, gate = self.in_proj(x).chunk(2, dim=-1)
        content = self.dw_conv(content.transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2)
        content = content * self.act_gate(gate)
        state, outputs = torch.zeros_like(content[:, 0]), []
        for frame in content.unbind(1):
            state = self.a.tanh() * state + self.b * frame
            outputs.append(self.c * state)
        return self.dropout(self.act_out(self.out_norm(torch.stack(outputs, dim=1))))


class TinyMamba(nn.Module):
    def __init__(self, inputs, hidden=512, layers=2):
        super().__init__()
        self.dropout = nn.Dropout(0.0)
        self.fc_1 = nn.Linear(inputs, hidden)
        self.act_func = nn.ReLU(inplace=True)
        self.blocks = nn.ModuleList([TinyMambaBlock(hidden) for _ in range(layers)])
        self.fc_2 = nn.Linear(hidden, 144)

    def forward(self, x):
        x = self.act_func(self.dropout(self.fc_1(x)))
        for block in self.blocks:
            x = block(x)
        return self.fc_2(x)


class HAR(nn.Module):
    def __init__(self, classes=32, hidden=512):
        super().__init__()
        self.net_s1 = TemporalBiLSTM(54, 144, hidden)
        self.classifier = nn.Linear(144, classes)

    def logits(self, x, lengths=None):
        features = self.net_s1(x)
        if lengths is None:
            final = features[:, -1]
        else:
            indices = lengths.to(x.device).long().reshape(-1) - 1
            final = features[torch.arange(len(x), device=x.device), indices]
        return self.classifier(final)

    def forward(self, x, lengths=None):
        return self.logits(x, lengths).softmax(dim=-1)


class JRE(nn.Module):
    def __init__(self, har, classes=32, hidden=512, activation="sigmoid"):
        super().__init__()
        self.net_s1 = TemporalBiLSTM(54 + classes, 36, hidden, activation=activation)
        self.act_classifier = har

    def train(self, mode=True):
        super().train(mode)
        self.act_classifier.eval()
        return self

    def forward(self, x, activity=None, lengths=None):
        if activity is None:
            with torch.no_grad():
                activity = self.act_classifier(x, lengths).unsqueeze(1).expand(-1, x.shape[1], -1)
        # JRE outputs are relevance features, not a probability distribution.
        return self.net_s1(torch.cat((x, activity), dim=-1)), activity


class JRPoser(nn.Module):
    def __init__(self, classes=32, hidden=512, layers=2, architecture="Mamba", jre_activation="sigmoid"):
        super().__init__()
        if architecture not in ("Mamba", "BiLSTM"):
            raise ValueError("This minimal implementation supports Mamba and BiLSTM")
        self.act_classifier = HAR(classes, hidden)
        self.jrmap_estimator = JRE(self.act_classifier, classes, hidden, jre_activation)
        inputs = 90 + classes
        self.net_s1 = TinyMamba(inputs, hidden, layers) if architecture == "Mamba" else TemporalBiLSTM(inputs, 144, hidden, layers)
        self.classes = classes

    def train(self, mode=True):
        super().train(mode)
        self.act_classifier.eval()
        self.jrmap_estimator.eval()
        return self

    def forward(self, x, mode="act_jrmap_pose", lengths=None):
        with torch.no_grad():
            activity = x.new_zeros((*x.shape[:2], self.classes))
            if mode in ("act_pose", "act_jrmap_pose"):
                activity = self.act_classifier(x, lengths).unsqueeze(1).expand(-1, x.shape[1], -1)
            maps = x.new_zeros((*x.shape[:2], 36))
            if mode in ("jrmap_pose", "act_jrmap_pose"):
                maps, _ = self.jrmap_estimator(x, activity, lengths)
        return self.net_s1(torch.cat((x, activity, maps), dim=-1))


def load_model(path, device="cpu", activation=None):
    from .configuration import require_checkpoint
    checkpoint = trusted_load(require_checkpoint(path))
    state, meta = checkpoint["model"], checkpoint.get("jrposer", {})
    activation = activation or meta.get("jre_activation")
    if activation not in ("relu", "sigmoid"):
        raise ValueError("Legacy checkpoint: specify --jre-activation relu|sigmoid; weights do not encode activation")
    classes = state["act_classifier.classifier.weight"].shape[0]
    hidden, inputs = state["net_s1.fc_1.weight"].shape
    if classes not in (32, 34) or inputs != 90 + classes:
        raise ValueError("Unsupported checkpoint dimensions: expected 54+C+36 inputs")
    architecture = "Mamba" if "net_s1.blocks.0.a" in state else "BiLSTM"
    if architecture == "Mamba":
        layers = len({k.split(".")[2] for k in state if k.startswith("net_s1.blocks.")})
    else:
        layers = 1 + max(int(k.split("weight_ih_l")[1].split("_")[0]) for k in state if k.startswith("net_s1.lstm.weight_ih_l"))
    model = JRPoser(classes, hidden, layers, architecture, activation)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, dict(meta, classes=classes, hidden=hidden, layers=layers, architecture=architecture,
                       jre_activation=activation, source_epoch=checkpoint.get("epoch", meta.get("epoch")))
