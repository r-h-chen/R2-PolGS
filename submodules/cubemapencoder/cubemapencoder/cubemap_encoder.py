import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import custom_bwd, custom_fwd

try:
    import _cubemapencoder as _backend
except ImportError:
    from .backend import _backend

_interp_to_id = {
    'nearest': 0,
    'linear': 1
}

class _cubemap_encode(torch.autograd.Function):
    @staticmethod
    @custom_fwd(cast_inputs=torch.float32)
    def forward(ctx, inputs, embeddings, fail_value, interpolation, enable_seamless):
        embeddings = embeddings.contiguous()
        inputs = inputs.contiguous()

        C = embeddings.shape[1]
        L = embeddings.shape[2]
        B = inputs.shape[0]

        outputs = torch.empty([C,B],dtype=embeddings.dtype,device=embeddings.device)

        _backend.cubemap_encode_forward(
            inputs, embeddings, fail_value, outputs, interpolation, enable_seamless,
            B, C, L
        )

        params = torch.tensor([interpolation,enable_seamless], dtype=torch.int64)
        ctx.save_for_backward(inputs, embeddings, params)
        return outputs

    @staticmethod
    @custom_bwd
    def backward(ctx, grad_outputs):
        inputs, embeddings, params = ctx.saved_variables
        grad_outputs = grad_outputs.contiguous()

        C = embeddings.shape[1]
        L = embeddings.shape[2]
        B = inputs.shape[0]

        grad_embeddings = torch.zeros_like(embeddings)
        grad_inputs = torch.empty_like(inputs)
        grad_fail =  torch.zeros([C], dtype=embeddings.dtype, device=embeddings.device)

        _backend.cubemap_encode_backward(
            grad_outputs, inputs, embeddings,
            grad_embeddings, grad_inputs, grad_fail,
            params[0].item(), params[1].item(),
            B, C, L
        )
        return grad_inputs, grad_embeddings, grad_fail, None, None

cubemap_encode = _cubemap_encode.apply


class CubemapEncoder(nn.Module):
    def __init__(self, output_dim=3, resolution=128, interpolation='linear'):
        super().__init__()

        self.input_dim = 3
        self.output_dim = output_dim
        self.resolution = resolution
        self.interpolation = interpolation
        self.interp_id = _interp_to_id[interpolation]
        self.seamless = 1

        self.base_resolution = 16
        
        self.num_levels = int(np.log2(resolution / self.base_resolution)) + 1
        
        params_list = []
        L = float(self.base_resolution)
        n_elems = 0
        
        for ii in range(self.num_levels):
            iL = int(np.ceil(L))
            param = nn.Parameter(torch.rand(6, self.output_dim, iL, iL) * 10 - 5)
            n_elems += 6 * self.output_dim * iL * iL
            params_list.append(param)
            L = L * 2.0
            
        self.params_list = nn.ParameterList(params_list)
        self.fail_value = nn.Parameter(torch.zeros(self.output_dim))
        self.n_elems = n_elems

    def __repr__(self):
        return f"CubemapEncoder(Roughness-Aware): input_dim={self.input_dim} output_dim={self.output_dim} max_resolution={self.resolution} num_levels={self.num_levels} -> {self.n_elems}"

    def forward(self, inputs, roughness=None):
        """
        inputs: [N, 3]
        roughness: [N, 1]
        """
        if roughness is None:
            outputs = cubemap_encode(inputs, self.params_list[-1], self.fail_value, self.interp_id, self.seamless)
            return outputs.permute(1,0) # CxN -> NxC
            
        r_norm = torch.clamp((roughness - 0.09) / 0.9, 0.0, 1.0)
        
        max_lod = self.num_levels - 1.0001
        lod_float = max_lod * (1.0 - (r_norm ** 2))   # [N, 1]  
        
        lod_low = torch.floor(lod_float).long() # [N, 1]
        lod_high = lod_low + 1                  # [N, 1]
        weight_high = lod_float - lod_low       # [N, 1]
        weight_low = 1.0 - weight_high          # [N, 1]
        
        outputs = []
        for ii in range(self.num_levels):
            out_level = cubemap_encode(inputs, self.params_list[ii], self.fail_value, self.interp_id, self.seamless)
            outputs.append(out_level.permute(1, 0)) # [N, 3]
            
        outputs_tensor = torch.stack(outputs, dim=1) # [N, num_levels, 3]
        
        N = inputs.shape[0]
        batch_indices = torch.arange(N, device=inputs.device).unsqueeze(1) # [N, 1]
        
        color_low = outputs_tensor[batch_indices, lod_low]   # [N, 1, 3]
        color_high = outputs_tensor[batch_indices, lod_high] # [N, 1, 3]
        
        final_color = color_low * weight_low.unsqueeze(-1) + color_high * weight_high.unsqueeze(-1)
        
        return final_color.squeeze(1) # [N, 3]


class MipCubemapEncoder(nn.Module):
    def __init__(self, num_levels=4, level_dim=6, per_level_scale=4, base_resolution=4,interpolation='linear',concat=True):
        super().__init__()
        # default 4x 16x 64x 256x

        self.input_dim = 3
        self.num_levels = num_levels
        self.level_dim = level_dim # encode channels per level
        self.per_level_scale = per_level_scale
        self.base_resolution = base_resolution
        self.concat = concat
        self.output_dim = num_levels * level_dim if concat else level_dim

        self.interpolation = interpolation
        self.interp_id = _interp_to_id[interpolation]
        self.seamless = 1

        params_list = []
        L = float(base_resolution)
        n_elems = 0
        for ii in range(num_levels):
            iL = int(np.ceil(L))
            param = nn.Parameter(torch.empty(6,self.level_dim,iL,iL))
            n_elems += 6 * self.level_dim * iL * iL
            params_list.append(param)
            L = L * per_level_scale
        self.params_list = nn.ParameterList(params_list)

        self.fail_value = nn.Parameter(torch.zeros(self.level_dim))
        n_elems += self.level_dim
        self.n_elems = n_elems # total parameters

        self.reset_parameters()

    def reset_parameters(self):
        std = 1e-4
        for ii in range(self.num_levels):
            self.params_list[ii].data.uniform_(-std,std)

    def __repr__(self):
        return f"MipCubemapEncoder: input_dim={self.input_dim} num_levels={self.num_levels} level_dim={self.level_dim} base_resolution={self.base_resolution} -> {self.n_elems} per_level_scale={self.per_level_scale:.4f} interpolation={self.interpolation} seamless={self.seamless}"

    def forward(self, inputs):
        outputs = []
        for ii in range(self.num_levels):
            x = cubemap_encode(inputs, self.params_list[ii], self.fail_value, self.interp_id, self.seamless)
            outputs.append(x)
        if self.concat:
            outputs = torch.cat(outputs,dim=0)
        else:
            outputs = sum(outputs)
        return outputs.permute(1,0) # CxN -> NxC
    
