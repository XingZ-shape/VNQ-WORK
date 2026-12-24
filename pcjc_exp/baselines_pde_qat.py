"""PDE-QAT baseline under the Burgers benchmark."""

from ._common import *
from .physics import ScalarPhysics
from .quantization import _model_net, _replace_linear_children, get_fp_linear_layers, ste_round

class LearnableSymmetricWeightQuantizer(nn.Module):
    """Per-tensor signed uniform weight fake quantizer with trainable range.

    This follows the uploaded PDE-QAT paper's model-quantization meaning:
      W = s_W * W_int + eps_W,
    using one scale/range for the whole weight tensor of a layer. It is not
    channel-wise, not physics-aware, and not mixed precision.
    """
    def __init__(self, bits: int, init_alpha: torch.Tensor, eps: float = 1e-8):
        super().__init__()
        self.bits = int(bits)
        self.eps = float(eps)
        init_alpha = torch.as_tensor(init_alpha).detach().float().clamp_min(self.eps)
        # softplus(log_alpha_raw) + eps = alpha.  Inverse softplus init.
        raw = torch.log(torch.expm1(init_alpha - self.eps).clamp_min(self.eps))
        self.log_alpha_raw = nn.Parameter(raw.reshape(()))

    def alpha(self) -> torch.Tensor:
        return F.softplus(self.log_alpha_raw) + self.eps

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if self.bits >= 32:
            return w
        qmax = 2 ** (self.bits - 1) - 1
        qmin = -qmax - 1
        alpha = self.alpha().to(device=w.device, dtype=w.dtype)
        scale = alpha / max(1, qmax)
        w_clip = torch.clamp(w, -alpha, alpha)
        w_int = ste_round(w_clip / scale)
        w_int = torch.clamp(w_int, qmin, qmax)
        return w_int * scale


class LearnableAffineActivationQuantizer(nn.Module):
    """Per-tensor asymmetric affine activation fake quantizer with trainable range.

    This implements the paper's activation form
        v = s_v * (v_int - z_v) + eps_v
    and the paper's q(x; s, z, b) = clamp(round(x/s) + z, 0, 2^b - 1).
    The min/max range is initialized by calibration data and then optimized
    during QAT, matching the paper's statement that quantization ranges can be
    trainable parameters.
    """
    def __init__(self, bits: int, init_min: torch.Tensor, init_max: torch.Tensor, eps: float = 1e-8):
        super().__init__()
        self.bits = int(bits)
        self.eps = float(eps)
        init_min = torch.as_tensor(init_min).detach().float().reshape(())
        init_max = torch.as_tensor(init_max).detach().float().reshape(())
        if float(init_max - init_min) < self.eps:
            init_max = init_min + 1.0
        center = 0.5 * (init_min + init_max)
        width = (init_max - init_min).clamp_min(self.eps)
        raw_width = torch.log(torch.expm1(width - self.eps).clamp_min(self.eps))
        self.center = nn.Parameter(center.clone())
        self.raw_width = nn.Parameter(raw_width.clone())

    def bounds(self) -> Tuple[torch.Tensor, torch.Tensor]:
        width = F.softplus(self.raw_width) + self.eps
        return self.center - 0.5 * width, self.center + 0.5 * width

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.bits >= 32:
            return x
        qmin = 0.0
        qmax = float(2 ** self.bits - 1)
        xmin, xmax = self.bounds()
        xmin = xmin.to(device=x.device, dtype=x.dtype)
        xmax = xmax.to(device=x.device, dtype=x.dtype)
        scale = ((xmax - xmin) / qmax).clamp_min(torch.tensor(self.eps, device=x.device, dtype=x.dtype))
        zero_point = torch.clamp(ste_round(-xmin / scale), qmin, qmax)
        x_int = ste_round(x / scale + zero_point)
        x_int = torch.clamp(x_int, qmin, qmax)
        return (x_int - zero_point) * scale


class PDEQATLinear(nn.Module):
    """Linear layer used by the PDE-QAT baseline.

    Quantized layers fake-quantize the layer input activation and the layer
    weights; bias and output accumulation stay floating point. Non-quantized
    layers are ordinary trainable floating-point Linear layers. This is exactly
    the quantization scope used in the paper: only layers based on matrix
    multiplication are quantized, while first/last layers may be left in FP.
    """
    def __init__(self, fp: nn.Linear, quantize: bool, weight_bits: int, activation_bits: int,
                 act_min: Optional[torch.Tensor] = None, act_max: Optional[torch.Tensor] = None):
        super().__init__()
        self.quantize = bool(quantize)
        self.weight = nn.Parameter(fp.weight.detach().clone())
        self.bias = nn.Parameter(fp.bias.detach().clone()) if fp.bias is not None else None
        self.weight_bits = int(weight_bits)
        self.activation_bits = int(activation_bits)
        if self.quantize:
            init_alpha = fp.weight.detach().abs().amax().clamp_min(1e-8)
            self.wq = LearnableSymmetricWeightQuantizer(self.weight_bits, init_alpha)
            if act_min is None or act_max is None:
                act_min = torch.tensor(-1.0)
                act_max = torch.tensor(1.0)
            self.aq = LearnableAffineActivationQuantizer(self.activation_bits, act_min, act_max)
        else:
            self.wq = None
            self.aq = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.quantize:
            return F.linear(x, self.weight, self.bias)
        xq = self.aq(x)
        wq = self.wq(self.weight)
        return F.linear(xq, wq, self.bias)

    def quant_params(self) -> List[nn.Parameter]:
        if not self.quantize:
            return []
        return list(self.wq.parameters()) + list(self.aq.parameters())


class PDEQATMLP(nn.Module):
    """QAT baseline for the uploaded neural-PDE quantization paper.

    Design choices constrained by the paper and by this benchmark:
      - Starts from a pre-trained FP32 MLP.
      - Quantizes weights and activations of matrix-multiplication layers.
      - Leaves first and last Linear layers unquantized by default.
      - Leaves bias and output accumulation in floating point.
      - Uses affine uniform activation quantization with zero-point.
      - Uses trainable quantization ranges during QAT.
      - Fine-tunes all network weights plus quantization ranges on the original
        PINN/PDE-surrogate loss; no PCJC/physics-aware objective is added.
    """
    def __init__(self, fp_model: nn.Module, weight_bits: int = 4, activation_bits: int = 8,
                 activation_ranges: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                 quantize_first: bool = True, quantize_last: bool = True,
                 quantize_first_last: Optional[bool] = None):
        super().__init__()
        if quantize_first_last is not None:
            quantize_first = bool(quantize_first_last)
            quantize_last = bool(quantize_first_last)
        linear_layers = get_fp_linear_layers(fp_model)
        n_linear = len(linear_layers)
        self.net = copy.deepcopy(_model_net(fp_model))

        def replace(layer: nn.Linear, linear_idx: int) -> nn.Module:
            quantize = True
            if linear_idx == 0 and not quantize_first:
                quantize = False
            if linear_idx == n_linear - 1 and not quantize_last:
                quantize = False
            act_min = act_max = None
            if activation_ranges is not None and linear_idx < len(activation_ranges):
                act_min, act_max = activation_ranges[linear_idx]
            return PDEQATLinear(layer, quantize=quantize,
                                weight_bits=weight_bits,
                                activation_bits=activation_bits,
                                act_min=act_min, act_max=act_max)

        replaced = _replace_linear_children(self.net, replace)
        if replaced != n_linear:
            raise RuntimeError('Linear replacement count mismatch')
        self.weight_bits = int(weight_bits)
        self.activation_bits = int(activation_bits)
        self.quantize_first = bool(quantize_first)
        self.quantize_last = bool(quantize_last)
        self.quantize_first_last = bool(self.quantize_first and self.quantize_last)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)

    def quant_layers(self) -> List[PDEQATLinear]:
        return [m for m in self.modules() if isinstance(m, PDEQATLinear) and m.quantize]

    def quant_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for m in self.quant_layers():
            params.extend(m.quant_params())
        return params

    def quant_range_regularization(self) -> torch.Tensor:
        regs = []
        for m in self.quant_layers():
            regs.append(torch.log1p(m.wq.alpha()).pow(2))
            amin, amax = m.aq.bounds()
            regs.append(torch.log1p((amax - amin).abs()).pow(2))
        if not regs:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return torch.stack([r.reshape(()) for r in regs]).mean()

    def effective_avg_weight_bits(self) -> float:
        total_bits = 0
        total_params = 0
        for layer in self.modules():
            if isinstance(layer, PDEQATLinear):
                b = self.weight_bits if layer.quantize else 32
                total_bits += int(b * layer.weight.numel())
                total_params += layer.weight.numel()
        return total_bits / max(1, total_params)

    def first_last_policy(self) -> Dict[str, float]:
        return {
            'first_layer_quantized': float(self.quantize_first),
            'last_layer_quantized': float(self.quantize_last),
            'effective_avg_weight_bits': float(self.effective_avg_weight_bits()),
        }


def calibrate_pde_qat_activation_ranges(fp_model: nn.Module, physics: ScalarPhysics, device: torch.device,
                                        batches: int, batch: int, quantize_first_last: bool = False) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Initialize activation quantization ranges from training/calibration data.

    The paper uses AIMET's optimization/calibration on training data before QAT.
    Under this synthetic benchmark there is no stored finite training set, so we
    sample the same training distribution used by the FP32 PINN. This is the
    benchmark-equivalent implementation of that calibration step.
    """
    fp_model.eval()
    linear_modules = get_fp_linear_layers(fp_model)
    n_linear = len(linear_modules)
    mins = [float('inf')] * n_linear
    maxs = [float('-inf')] * n_linear
    handles = []

    def make_hook(idx: int):
        def hook(module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach()
            mins[idx] = min(mins[idx], float(x.amin().item()))
            maxs[idx] = max(maxs[idx], float(x.amax().item()))
        return hook

    for idx, module in enumerate(linear_modules):
        handles.append(module.register_forward_pre_hook(make_hook(idx)))
    with torch.no_grad():
        for _ in range(max(1, int(batches))):
            xt = physics.sample_interior(int(batch), device)
            _ = fp_model(xt)
    for h in handles:
        h.remove()

    ranges: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for idx in range(n_linear):
        mn, mx = mins[idx], maxs[idx]
        if not math.isfinite(mn) or not math.isfinite(mx) or mx <= mn:
            mn, mx = -1.0, 1.0
        # A small margin reduces immediate clipping from finite-sample calibration.
        width = mx - mn
        mn = mn - 0.01 * width
        mx = mx + 0.01 * width
        ranges.append((torch.tensor(mn), torch.tensor(mx)))
    if not quantize_first_last:
        # Keep entries for indexing consistency; they are simply unused by first/last layers.
        pass
    return ranges


def train_pde_qat_burgers(model: PDEQATMLP, physics: ScalarPhysics, device: torch.device,
                          steps: int, batch: int, lr: float, pde_w: float, bc_w: float,
                          range_reg: float = 1e-6) -> None:
    """QAT fine-tuning on the original benchmark loss.

    This deliberately does not use PCJC damage, PDE-codebook losses, residual
    matching to FP32, or any other physics-preserving quantization objective.
    The PDE residual and boundary terms are already part of the benchmark's
    original FP32 training loss, so using them here is the faithful analogue of
    "fine-tune the quantized network on the original loss function".
    """
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(1, int(steps) + 1):
        xt = physics.sample_interior(batch, device)
        u_true = physics.exact_solution(xt)
        u_pred = model(xt)
        loss_data = F.mse_loss(u_pred, u_true)
        loss_pde = physics.pde_residual(model, xt).pow(2).mean()
        loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(max(8, batch // 4), device))
        loss = loss_data + pde_w * loss_pde + bc_w * loss_bc + float(range_reg) * model.quant_range_regularization()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, int(steps) // 5) == 0:
            print(f"[PDE-QAT] {step:05d} loss={loss.item():.3e} data={loss_data.item():.3e} pde={loss_pde.item():.3e} bc={loss_bc.item():.3e}")
    model.eval()
