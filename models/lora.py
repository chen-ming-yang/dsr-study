import torch
import torch.nn as nn
import math


class LoRALayer(nn.Module):
    """Manual LoRA implementation that doesn't cause graph retention issues."""
    
    def __init__(self, original_layer: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.05):
        super().__init__()
        self.original_layer = original_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        
        in_features = original_layer.in_features
        out_features = original_layer.out_features
        
        # Freeze original layer
        for param in original_layer.parameters():
            param.requires_grad = False
        
        # LoRA layers
        self.lora_A = nn.Linear(in_features, r, bias=False)
        self.lora_B = nn.Linear(r, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        # Original forward (frozen, but don't use no_grad to avoid graph issues)
        original_out = self.original_layer(x)
        
        # LoRA forward (with grad)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        
        return original_out + lora_out


def apply_lora_to_model(model: nn.Module, target_modules: list, r: int = 8, alpha: int = 16, dropout: float = 0.05):
    """Apply LoRA to specific modules in a model."""
    replaced = []
    for name, module in list(model.named_modules()):
        if any(target in name for target in target_modules):
            if isinstance(module, nn.Linear):
                # Get parent module
                parts = name.split('.')
                parent = model
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                child_name = parts[-1]
                
                # Replace with LoRA layer
                lora_layer = LoRALayer(module, r, alpha, dropout)
                setattr(parent, child_name, lora_layer)
                replaced.append(name)
    
    for name in replaced:
        print(f"Applied LoRA to {name}")
