"""Tensor-Compressed QAT baseline under the Burgers benchmark."""

from ._common import *
from .models import create_coordinate_model
from .physics import ScalarPhysics
from .quantization import _model_net, _replace_linear_children, get_fp_linear_layers, ste_round

@dataclass(frozen=True)
class SMXConfig:
    """Square-block MX-INT quantization.

    Implements the paper's Eq. (8): each 4 x 4 block shares one power-of-two
    exponent/scale,
        shared_exp[i] = floor(log2(max(abs(X[i]))) - emax)
        s[i] = 2 ** shared_exp[i]
        X_hat[i] = s[i] * round(X[i] / s[i])

    This is an algorithm-level PyTorch implementation of the quantization rule.
    It intentionally excludes the paper's PINTA hardware datapath and bit-serial
    accumulator details, because those are accelerator details rather than model
    quantization modules.
    """
    bits: int = 8
    block_size: int = 4
    emax: Optional[int] = None
    eps: float = 1e-30
    ste: bool = True
    clamp_integer: bool = True

    @property
    def qmin(self) -> int:
        return -(2 ** (self.bits - 1))

    @property
    def qmax(self) -> int:
        return 2 ** (self.bits - 1) - 1

    @property
    def effective_emax(self) -> int:
        # The paper does not expose the exact emax convention. For a signed
        # integer mantissa, floor(log2(qmax)) is the faithful fake-quantization
        # interpretation of "maximum exponent value" in Eq. (8).
        if self.emax is not None:
            return int(self.emax)
        return int(math.floor(math.log2(max(1, self.qmax))))


class SMXQuantizer(nn.Module):
    """4 x 4 square-block MX-INT fake quantizer used during QAT."""
    def __init__(self, config: SMXConfig):
        super().__init__()
        self.config = config

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.bits >= 32:
            return x
        q = self._quantize_dequantize(x)
        if self.config.ste:
            return x + (q - x).detach()
        return q

    def hard(self, x: torch.Tensor) -> torch.Tensor:
        if self.config.bits >= 32:
            return x
        return self._quantize_dequantize(x)

    def _quantize_dequantize(self, x: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        orig_shape = x.shape
        if x.dim() == 0:
            x2 = x.reshape(1, 1)
        elif x.dim() == 1:
            x2 = x.reshape(1, -1)
        else:
            x2 = x.reshape(-1, x.shape[-1])

        b = int(cfg.block_size)
        rows, cols = x2.shape
        pad_rows = (b - rows % b) % b
        pad_cols = (b - cols % b) % b
        xpad = F.pad(x2, (0, pad_cols, 0, pad_rows))
        pr, pc = xpad.shape
        blocks = xpad.reshape(pr // b, b, pc // b, b).permute(0, 2, 1, 3).contiguous()
        block_absmax = blocks.abs().amax(dim=(-1, -2), keepdim=True).clamp_min(cfg.eps)
        shared_exp = torch.floor(torch.log2(block_absmax) - float(cfg.effective_emax))
        scale = torch.pow(torch.tensor(2.0, device=x.device, dtype=x.dtype), shared_exp)
        qint = ste_round(blocks / scale)
        if cfg.clamp_integer:
            qint = torch.clamp(qint, cfg.qmin, cfg.qmax)
        qblocks = qint * scale
        ypad = qblocks.permute(0, 2, 1, 3).contiguous().reshape(pr, pc)
        y2 = ypad[:rows, :cols]
        return y2.reshape(orig_shape)


class TensorCompressQATLinear(nn.Module):
    """Trainable SMX Linear layer for the paper-faithful QAT baseline.

    During forward: activations and weights are quantized with SMX.
    During backward: activation gradients are quantized to G-bit via hooks, and
    parameter gradients are quantized by TensorCompressQATMLP.quantize_gradients_().
    """
    def __init__(self, fp: nn.Linear, weight_bits: int = 8, activation_bits: int = 8,
                 gradient_bits: int = 12, block_size: int = 4, quantize_activation_grad: bool = True):
        super().__init__()
        self.weight = nn.Parameter(fp.weight.detach().clone())
        if fp.bias is not None:
            self.bias = nn.Parameter(fp.bias.detach().clone())
        else:
            self.bias = None
        self.wq = SMXQuantizer(SMXConfig(bits=weight_bits, block_size=block_size, ste=True))
        self.aq = SMXQuantizer(SMXConfig(bits=activation_bits, block_size=block_size, ste=True))
        self.gq = SMXQuantizer(SMXConfig(bits=gradient_bits, block_size=block_size, ste=False))
        self.quantize_activation_grad = bool(quantize_activation_grad)

    def _activation_quant(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.aq(x)
        if self.quantize_activation_grad and xq.requires_grad:
            xq.register_hook(lambda g: self.gq.hard(g))
        return xq

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self._activation_quant(x)
        wq = self.wq(self.weight)
        return F.linear(xq, wq, self.bias)

    def diff_forward(self, x: torch.Tensor, delta: torch.Tensor, mode: str = 'diffquant') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perturbed linear forward exactly following the paper's DiffQuant statement.

        mode='naive':     Y+ = Q(X + δ) W^T + b, Y- = Q(X - δ) W^T + b
        mode='diffquant': Y+ = Q(X)W^T + Q(δ)W^T + b, Y- = Q(X)W^T - Q(δ)W^T + b
        """
        wq = self.wq(self.weight)
        if mode == 'naive':
            y = F.linear(self._activation_quant(x), wq, self.bias)
            y_plus = F.linear(self._activation_quant(x + delta), wq, self.bias)
            y_minus = F.linear(self._activation_quant(x - delta), wq, self.bias)
        elif mode == 'diffquant':
            xq = self._activation_quant(x)
            dq = self._activation_quant(delta)
            y = F.linear(xq, wq, self.bias)
            yd = F.linear(dq, wq, None)
            y_plus = y + yd
            y_minus = y - yd
        else:
            raise ValueError(mode)
        return y, y_plus, y_minus


class TensorCompressQATMLP(nn.Module):
    """Paper-faithful model-quantization baseline on the user's MLP benchmark.

    This is QAT, not PTQ:
      - trainable weights are used;
      - forward uses SMX W/A quantization;
      - backward uses G-bit gradient quantization;
      - PDE residual during training uses Stein estimator + DiffQuant.

    TT/PRS is not instantiated here because the user's benchmark fixes the network
    model to the existing MLP. Adding TT layers would change the network model and
    would no longer be a comparison under the same benchmark architecture.
    """
    def __init__(self, fp_model: nn.Module, weight_bits: int = 8, activation_bits: int = 8,
                 gradient_bits: int = 12, block_size: int = 4, quantize_activation_grad: bool = True,
                 quantize_first: bool = True, quantize_last: bool = True):
        super().__init__()
        linear_layers = get_fp_linear_layers(fp_model)
        n_linear = len(linear_layers)
        self.quantize_first = bool(quantize_first)
        self.quantize_last = bool(quantize_last)
        self.net = copy.deepcopy(_model_net(fp_model))

        def replace(layer: nn.Linear, linear_idx: int) -> nn.Module:
            should_quantize = True
            if linear_idx == 0 and not self.quantize_first:
                should_quantize = False
            if linear_idx == n_linear - 1 and not self.quantize_last:
                should_quantize = False
            if should_quantize:
                return TensorCompressQATLinear(
                    layer, weight_bits=weight_bits, activation_bits=activation_bits,
                    gradient_bits=gradient_bits, block_size=block_size,
                    quantize_activation_grad=quantize_activation_grad
                )
            fp_copy = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None)
            fp_copy.weight.data.copy_(layer.weight.detach())
            if layer.bias is not None:
                fp_copy.bias.data.copy_(layer.bias.detach())
            return fp_copy

        replaced = _replace_linear_children(self.net, replace)
        if replaced != n_linear:
            raise RuntimeError('Linear replacement count mismatch')
        self.weight_bits = int(weight_bits)
        self.activation_bits = int(activation_bits)
        self.gradient_bits = int(gradient_bits)
        self.block_size = int(block_size)
        self.grad_quantizer = SMXQuantizer(SMXConfig(bits=gradient_bits, block_size=block_size, ste=False))

    @classmethod
    def from_random_mlp(cls, width: int, depth: int, device: torch.device, **kwargs: object) -> 'TensorCompressQATMLP':
        input_dim = int(kwargs.pop('input_dim', 2))
        output_dim = int(kwargs.pop('output_dim', 1))
        model_arch = str(kwargs.pop('model_arch', 'mlp'))
        fourier_features = int(kwargs.pop('fourier_features', 64))
        fourier_sigma = float(kwargs.pop('fourier_sigma', 10.0))
        siren_omega0 = float(kwargs.pop('siren_omega0', 30.0))
        pirate_alpha_init = float(kwargs.pop('pirate_alpha_init', -4.0))
        fp_model = create_coordinate_model(
            model_arch=model_arch,
            width=width,
            depth=depth,
            input_dim=input_dim,
            output_dim=output_dim,
            fourier_features=fourier_features,
            fourier_sigma=fourier_sigma,
            siren_omega0=siren_omega0,
            pirate_alpha_init=pirate_alpha_init,
        ).to(device)
        return cls(fp_model, **kwargs).to(device)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)

    def quantize_gradients_(self) -> None:
        """INT12/SMX gradient quantization for parameters in quantized TC layers only.

        If a first/last layer is excluded from quantization, it remains a normal
        FP Linear layer and its gradients are not quantized either. This keeps
        the first/last policy semantically consistent.
        """
        for layer in self.modules():
            if isinstance(layer, TensorCompressQATLinear):
                for p in layer.parameters():
                    if p.grad is not None:
                        p.grad.data = self.grad_quantizer.hard(p.grad.data)

    def effective_avg_weight_bits(self) -> float:
        total_bits = 0
        total_params = 0
        for layer in self.modules():
            if isinstance(layer, TensorCompressQATLinear):
                total_bits += int(self.weight_bits * layer.weight.numel())
                total_params += layer.weight.numel()
            elif isinstance(layer, nn.Linear):
                total_bits += int(32 * layer.weight.numel())
                total_params += layer.weight.numel()
        return total_bits / max(1, total_params)

    def first_last_policy(self) -> Dict[str, float]:
        return {
            'first_layer_quantized': float(self.quantize_first),
            'last_layer_quantized': float(self.quantize_last),
            'effective_avg_weight_bits': float(self.effective_avg_weight_bits()),
        }

    def diff_forward(self, x: torch.Tensor, delta: torch.Tensor, mode: str = 'diffquant') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = x
        dz_plus = delta
        dz_minus = -delta
        for layer in self.net:
            if isinstance(layer, TensorCompressQATLinear):
                y, y_plus, y_minus = layer.diff_forward(z, dz_plus, mode=mode)
                z = y
                dz_plus = y_plus - y
                dz_minus = y - y_minus
            elif isinstance(layer, nn.Linear):
                y = layer(z)
                y_plus = layer(z + dz_plus)
                y_minus = layer(z - dz_minus)
                z = y
                dz_plus = y_plus - y
                dz_minus = y - y_minus
            elif isinstance(layer, nn.Tanh):
                y = torch.tanh(z)
                y_plus = torch.tanh(z + dz_plus)
                y_minus = torch.tanh(z - dz_minus)
                z = y
                # Paper Eq. (14): perturbation is recomputed after nonlinearity.
                dz_plus = y_plus - y
                dz_minus = y - y_minus
            else:
                y = layer(z)
                y_plus = layer(z + dz_plus)
                y_minus = layer(z - dz_minus)
                z = y
                dz_plus = y_plus - y
                dz_minus = y - y_minus
        return z, z + dz_plus, z - dz_minus


def tc_stein_derivatives(model: TensorCompressQATMLP, physics: ScalarPhysics, xt: torch.Tensor, sigma: float,
                         samples: int, mode: str = 'diffquant') -> Dict[str, torch.Tensor]:
    """Stein estimator for first derivatives and diagonal spatial Hessian terms."""
    y0 = model(xt)
    acc_grad = torch.zeros_like(xt)
    acc_lap = [
        torch.zeros(xt.shape[0], 1, device=xt.device, dtype=xt.dtype)
        for _ in range(int(physics.spatial_dim))
    ]
    for _ in range(int(samples)):
        delta = torch.randn_like(xt) * float(sigma)
        _, yp, ym = model.diff_forward(xt, delta, mode=mode)
        acc_grad = acc_grad + delta * (yp - ym) / (2.0 * sigma ** 2)

        for axis in range(int(physics.spatial_dim)):
            dx = torch.zeros_like(xt)
            dx[:, axis:axis + 1] = torch.randn_like(xt[:, axis:axis + 1]) * float(sigma)
            _, ypx, ymx = model.diff_forward(xt, dx, mode=mode)
            coeff = (dx[:, axis:axis + 1].pow(2) - sigma ** 2) / (2.0 * sigma ** 4)
            acc_lap[axis] = acc_lap[axis] + coeff * (ypx + ymx - 2.0 * y0)
    grad = acc_grad / max(1, int(samples))
    out: Dict[str, torch.Tensor] = {'u': y0}
    for idx, coord in enumerate(physics.coord_names):
        out[f'u_{coord}'] = grad[:, idx:idx + 1]
    for axis, coord in enumerate(physics.spatial_coord_names):
        out[f'u_{coord}{coord}'] = acc_lap[axis] / max(1, int(samples))
        if coord == 'x':
            out['u_xx'] = out[f'u_{coord}{coord}']
        elif coord == 'y':
            out['u_yy'] = out[f'u_{coord}{coord}']
    return out


def tc_pde_residual_stein(model: TensorCompressQATMLP, physics: ScalarPhysics, xt: torch.Tensor,
                          sigma: float, samples: int, mode: str = 'diffquant') -> torch.Tensor:
    d = tc_stein_derivatives(model, physics, xt, sigma=sigma, samples=samples, mode=mode)
    return physics.residual_from_derivatives(d, xt)


def tc_axis_derivative_stein(model: TensorCompressQATMLP, xt: torch.Tensor, axis: int, sigma: float,
                             samples: int, mode: str = 'diffquant') -> torch.Tensor:
    acc = torch.zeros(xt.shape[0], 1, device=xt.device, dtype=xt.dtype)
    for _ in range(int(samples)):
        delta = torch.zeros_like(xt)
        delta[:, axis:axis + 1] = torch.randn_like(xt[:, axis:axis + 1]) * float(sigma)
        _, yp, ym = model.diff_forward(xt, delta, mode=mode)
        acc = acc + delta[:, axis:axis + 1] * (yp - ym) / (2.0 * sigma ** 2)
    return acc / max(1, int(samples))


def tc_boundary_error_stein(model: TensorCompressQATMLP, physics: ScalarPhysics, boundary: torch.Tensor,
                            sigma: float, samples: int, mode: str = 'diffquant') -> torch.Tensor:
    if physics.boundary_type != 'periodic':
        return F.mse_loss(model(boundary), physics.exact_solution(boundary))
    if boundary.shape[1] != physics.input_dim and physics.spatial_dim == 1:
        x0 = torch.zeros_like(boundary)
        x1 = torch.ones_like(boundary)
        xt0 = torch.cat([x0, boundary], dim=1)
        xt1 = torch.cat([x1, boundary], dim=1)
        u0 = model(xt0)
        u1 = model(xt1)
        ux0 = tc_axis_derivative_stein(model, xt0, 0, sigma=sigma, samples=samples, mode=mode)
        ux1 = tc_axis_derivative_stein(model, xt1, 0, sigma=sigma, samples=samples, mode=mode)
        return (u0 - u1).pow(2).mean() + (ux0 - ux1).pow(2).mean()
    losses = []
    for axis in range(int(physics.spatial_dim)):
        lo = boundary.detach().clone()
        hi = boundary.detach().clone()
        lo[:, axis] = 0.0
        hi[:, axis] = 1.0
        u0 = model(lo)
        u1 = model(hi)
        du0 = tc_axis_derivative_stein(model, lo, axis, sigma=sigma, samples=samples, mode=mode)
        du1 = tc_axis_derivative_stein(model, hi, axis, sigma=sigma, samples=samples, mode=mode)
        losses.append((u0 - u1).pow(2).mean() + (du0 - du1).pow(2).mean())
    return torch.stack(losses).mean()


def train_tensorcompress_qat_burgers(model: TensorCompressQATMLP, physics: ScalarPhysics, device: torch.device,
                                     steps: int, batch: int, lr: float, pde_w: float, bc_w: float,
                                     sigma: float, se_samples: int, mode: str = 'diffquant') -> None:
    """Fully quantized training baseline: SMX W/A/G + Stein + DiffQuant."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(1, int(steps) + 1):
        xt = physics.sample_interior(batch, device)
        u_true = physics.exact_solution(xt)
        u_pred = model(xt)
        loss_data = F.mse_loss(u_pred, u_true)
        loss_pde = tc_pde_residual_stein(model, physics, xt, sigma=sigma, samples=se_samples, mode=mode).pow(2).mean()
        t_bc = physics.sample_boundary_times(max(8, batch // 4), device)
        loss_bc = tc_boundary_error_stein(model, physics, t_bc, sigma=sigma, samples=max(1, se_samples // 2), mode=mode)
        loss = loss_data + pde_w * loss_pde + bc_w * loss_bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        model.quantize_gradients_()
        opt.step()
        if step % max(1, int(steps) // 5) == 0:
            print(f"[TensorCompress-QAT] {step:05d} loss={loss.item():.3e} data={loss_data.item():.3e} se_pde={loss_pde.item():.3e} se_bc={loss_bc.item():.3e}")
    model.eval()


def tensorcompress_stein_residual_mse(model: TensorCompressQATMLP, physics: ScalarPhysics, device: torch.device,
                                      n_points: int = 512, sigma: float = 1e-2, samples: int = 16,
                                      mode: str = 'diffquant') -> float:
    model.eval()
    xt = physics.sample_interior(n_points, device)
    r = tc_pde_residual_stein(model, physics, xt, sigma=sigma, samples=samples, mode=mode)
    return float(r.pow(2).mean().detach().item())
