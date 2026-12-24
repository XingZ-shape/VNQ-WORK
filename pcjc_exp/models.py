"""Model definition and FP32 PINN training loop."""

from ._common import *
from .physics import ScalarPhysics

MODEL_ARCH_CHOICES = ('mlp', 'siren', 'fourier_mlp', 'piratenet')


class MLP(nn.Module):
    def __init__(self, width: int = 96, depth: int = 5, input_dim: int = 2, output_dim: int = 1):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = int(input_dim)
        for _ in range(depth):
            layers.append(nn.Linear(in_dim, width))
            layers.append(nn.Tanh())
            in_dim = width
        layers.append(nn.Linear(width, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


class Sine(nn.Module):
    def __init__(self, omega: float = 1.0):
        super().__init__()
        self.omega = float(omega)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega * x)


def _siren_init(layer: nn.Linear, omega: float, first_layer: bool = False) -> None:
    with torch.no_grad():
        in_dim = max(1, layer.weight.shape[1])
        if first_layer:
            bound = 1.0 / in_dim
        else:
            bound = math.sqrt(6.0 / in_dim) / max(float(omega), 1e-12)
        layer.weight.uniform_(-bound, bound)
        if layer.bias is not None:
            layer.bias.uniform_(-bound, bound)


class SIREN(nn.Module):
    """Sinusoidal representation network for coordinate PDE solutions."""

    def __init__(self, width: int = 512, depth: int = 5, input_dim: int = 2, output_dim: int = 1,
                 first_omega: float = 30.0, hidden_omega: float = 1.0):
        super().__init__()
        if int(depth) < 1:
            raise ValueError('SIREN depth must be at least 1 hidden layer')
        layers: List[nn.Module] = []
        first = nn.Linear(int(input_dim), int(width))
        _siren_init(first, first_omega, first_layer=True)
        layers.extend([first, Sine(first_omega)])
        for _ in range(int(depth) - 1):
            hidden = nn.Linear(int(width), int(width))
            _siren_init(hidden, hidden_omega)
            layers.extend([hidden, Sine(hidden_omega)])
        final = nn.Linear(int(width), int(output_dim))
        _siren_init(final, hidden_omega)
        layers.append(final)
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


class FourierFeatureEncoding(nn.Module):
    def __init__(self, input_dim: int, features: int = 64, sigma: float = 10.0):
        super().__init__()
        if int(features) < 1:
            raise ValueError('fourier_features must be positive')
        b = torch.randn(int(input_dim), int(features)) * float(sigma)
        self.register_buffer('B', b)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * xt.matmul(self.B)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


class FourierFeatureMLP(nn.Module):
    """Fourier-feature PINN coordinate network."""

    def __init__(self, width: int = 96, depth: int = 5, input_dim: int = 2, output_dim: int = 1,
                 fourier_features: int = 64, fourier_sigma: float = 10.0):
        super().__init__()
        if int(depth) < 1:
            raise ValueError('FourierFeatureMLP depth must be at least 1 hidden layer')
        layers: List[nn.Module] = [FourierFeatureEncoding(input_dim, fourier_features, fourier_sigma)]
        in_dim = 2 * int(fourier_features)
        for _ in range(int(depth)):
            layers.append(nn.Linear(in_dim, int(width)))
            layers.append(nn.Tanh())
            in_dim = int(width)
        layers.append(nn.Linear(int(width), int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


class PirateBlock(nn.Module):
    """Residual adaptive block inspired by PirateNets."""

    def __init__(self, width: int, alpha_init: float = -4.0):
        super().__init__()
        self.linear = nn.Linear(int(width), int(width))
        self.activation = nn.Tanh()
        self.alpha_raw = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.activation(self.linear(x))
        alpha = torch.sigmoid(self.alpha_raw).to(device=x.device, dtype=x.dtype)
        return (1.0 - alpha) * x + alpha * y


class PirateNet(nn.Module):
    """Physics-informed residual adaptive coordinate network."""

    def __init__(self, width: int = 96, depth: int = 5, input_dim: int = 2, output_dim: int = 1,
                 alpha_init: float = -4.0):
        super().__init__()
        if int(depth) < 1:
            raise ValueError('PirateNet depth must be at least 1 hidden layer')
        layers: List[nn.Module] = [
            nn.Linear(int(input_dim), int(width)),
            nn.Tanh(),
        ]
        for _ in range(int(depth) - 1):
            layers.append(PirateBlock(int(width), alpha_init=alpha_init))
        layers.append(nn.Linear(int(width), int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, xt: torch.Tensor) -> torch.Tensor:
        return self.net(xt)


def resolve_model_size(model_arch: str, width: Optional[int], depth: Optional[int]) -> Tuple[int, int]:
    arch = normalize_model_arch(model_arch)
    if arch == 'siren':
        return (512 if width is None else int(width), 5 if depth is None else int(depth))
    return (96 if width is None else int(width), 5 if depth is None else int(depth))


def normalize_model_arch(model_arch: str) -> str:
    arch = str(model_arch).strip().lower().replace('-', '_')
    aliases = {
        'tanh': 'mlp',
        'tanh_mlp': 'mlp',
        'pinn': 'mlp',
        'sine': 'siren',
        'fourier': 'fourier_mlp',
        'fourier_feature_mlp': 'fourier_mlp',
        'fourier_pinn': 'fourier_mlp',
        'pirate': 'piratenet',
        'pirate_net': 'piratenet',
    }
    arch = aliases.get(arch, arch)
    if arch not in MODEL_ARCH_CHOICES:
        raise ValueError(f'Unsupported model_arch={model_arch}. Choices: {MODEL_ARCH_CHOICES}')
    return arch


def create_coordinate_model(model_arch: str = 'mlp', width: Optional[int] = 96, depth: Optional[int] = 5,
                            input_dim: int = 2, output_dim: int = 1,
                            fourier_features: int = 64, fourier_sigma: float = 10.0,
                            siren_omega0: float = 30.0, pirate_alpha_init: float = -4.0) -> nn.Module:
    arch = normalize_model_arch(model_arch)
    resolved_width, resolved_depth = resolve_model_size(arch, width, depth)
    if arch == 'mlp':
        return MLP(width=resolved_width, depth=resolved_depth, input_dim=input_dim, output_dim=output_dim)
    if arch == 'siren':
        return SIREN(width=resolved_width, depth=resolved_depth, input_dim=input_dim, output_dim=output_dim,
                     first_omega=siren_omega0)
    if arch == 'fourier_mlp':
        return FourierFeatureMLP(width=resolved_width, depth=resolved_depth, input_dim=input_dim,
                                 output_dim=output_dim, fourier_features=fourier_features,
                                 fourier_sigma=fourier_sigma)
    if arch == 'piratenet':
        return PirateNet(width=resolved_width, depth=resolved_depth, input_dim=input_dim,
                         output_dim=output_dim, alpha_init=pirate_alpha_init)
    raise AssertionError(arch)


def train_fp32_pinn(model: nn.Module, physics: ScalarPhysics, device: torch.device, steps: int, batch: int,
                    lr: float, pde_w: float, bc_w: float) -> None:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for step in range(1, steps + 1):
        xt = physics.sample_interior(batch, device)
        u_true = physics.exact_solution(xt)
        u_pred = model(xt)
        loss_data = F.mse_loss(u_pred, u_true)
        loss_pde = physics.pde_residual(model, xt).pow(2).mean()
        loss_bc = physics.periodic_boundary_error(model, physics.sample_boundary_times(max(8, batch // 4), device))
        loss = loss_data + pde_w * loss_pde + bc_w * loss_bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % max(1, steps // 5) == 0:
            print(f"[FP32] {step:05d} loss={loss.item():.3e} data={loss_data.item():.3e} pde={loss_pde.item():.3e} bc={loss_bc.item():.3e}")
    model.eval()
