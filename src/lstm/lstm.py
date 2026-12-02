import torch
import torch.nn as nn

class PaLSTM(nn.Module):
    
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.25, output_size=2, batch_first=True):
        super(PaLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=batch_first,
            dropout=dropout if num_layers > 1 else 0.0
        )
        
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size, dtype=x.dtype, device=x.device)
        out, _ = self.lstm(x, (h0, c0))

        out = self.fc(out[:, -1, :])
        return out


def count_parameters(model):
    # {group: n}: the LSTM split by layer ("lstm.l0", "lstm.l1", ...), the other modules whole, and "total".
    # Counts frozen parameters too (the PA twin has requires_grad=False)
    counts = {}
    for name, p in model.named_parameters():
        module, _, pname = name.rpartition(".")
        suffix = pname.rsplit("_", 1)[-1]
        key = f"{module}.{suffix}" if suffix[:1] == "l" and suffix[1:].isdigit() else module
        counts[key] = counts.get(key, 0) + p.numel()
    counts["total"] = sum(counts.values())
    return counts
