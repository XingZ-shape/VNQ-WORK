"""Argument parser and JSON config loading for PCJC experiments."""

from pathlib import Path
import sys

from ._common import *
try:
    from .models import MODEL_ARCH_CHOICES, normalize_model_arch
except ImportError:
    MODEL_ARCH_CHOICES = ('mlp', 'siren', 'fourier_mlp', 'piratenet')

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
from .physics import available_equations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / 'configs' / 'default.json'

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--model_backend', type=str, default='mlp', choices=['mlp', 'poseidon_l'],
                   help='Model backend. The default mlp path is the original experiment; poseidon_l routes to the isolated Poseidon-L package.')
    p.add_argument('--model_arch', type=str, default='mlp', choices=MODEL_ARCH_CHOICES,
                   help='Coordinate-network architecture for --model_backend mlp: mlp, siren, fourier_mlp, or piratenet.')
    p.add_argument('--equation', type=str, default='burgers',
                   help='Equation benchmark to run: burgers, poisson, heat, hjb, darcy2d, or navier_stokes2d.')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--width', type=int, default=96)
    p.add_argument('--depth', type=int, default=5)
    p.add_argument('--fourier_features', type=int, default=64,
                   help='Number of random Fourier feature frequencies for --model_arch fourier_mlp.')
    p.add_argument('--fourier_sigma', type=float, default=10.0,
                   help='Gaussian frequency scale for --model_arch fourier_mlp.')
    p.add_argument('--siren_omega0', type=float, default=30.0,
                   help='First-layer omega_0 for --model_arch siren.')
    p.add_argument('--pirate_alpha_init', type=float, default=-4.0,
                   help='Initial raw residual gate for --model_arch piratenet.')
    p.add_argument('--train_steps', type=int, default=3000)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--train_lr', type=float, default=1e-3)
    p.add_argument('--fp32_pde_w', type=float, default=0.1)
    p.add_argument('--fp32_bc_w', type=float, default=0.1)
    p.add_argument('--checkpoint', type=str, default='fp32_burgers_pcjc.pt')
    p.add_argument('--force_train', action='store_true')

    p.add_argument('--uniform_bits', type=int, default=4)
    p.add_argument('--bit_choices', type=str, default='2,3,4,6,8')
    p.add_argument('--target_avg_bits', type=float, default=4.0)

    p.add_argument('--hutchinson_samples', type=int, default=8)
    p.add_argument('--lowrank_rank', type=int, default=4)
    p.add_argument('--sens_n_pde', type=int, default=192)
    p.add_argument('--sens_n_bc', type=int, default=96)
    p.add_argument('--sens_n_spec_x', type=int, default=96)
    p.add_argument('--sens_n_spec_t', type=int, default=4)

    p.add_argument('--alpha_grid', type=str, default='0.50,0.60,0.70,0.80,0.90,1.00,1.10,1.20')
    p.add_argument('--sensitivity_lambda', type=float, default=0.5)
    p.add_argument('--direction_lambda', type=float, default=1.0)

    # PCJC-PTQ: automatic codebook generator, no manual allowed/forbidden labels.
    p.add_argument('--pcjc_variant', type=str, default='auto',
                   choices=['auto', 'legacy', 'mlp_v2', 'fourier_v2', 'pirate_v2', 'siren_v2'],
                   help=('PCJC implementation. auto selects the isolated architecture-specific v2 route; '
                         'legacy preserves the original implementation.'))
    p.add_argument('--pcjc_runtime_mode', type=str, default='accelerated',
                   choices=['reference', 'accelerated', 'verify'],
                   help='Result-equivalent PCJC runtime implementation; verify compares accelerated setup kernels with the reference path.')
    p.add_argument('--mlp_pcjc_sensitivity_batches', type=int, default=4)
    p.add_argument('--mlp_pcjc_sensitivity_floor_ratio', type=float, default=1e-3)
    p.add_argument('--mlp_pcjc_output_w', type=float, default=1.0)
    p.add_argument('--mlp_pcjc_derivative_w', type=float, default=0.5)
    p.add_argument('--mlp_pcjc_pcjc_w', type=float, default=1.0)
    p.add_argument('--mlp_pcjc_sens_output_w', type=float, default=None)
    p.add_argument('--mlp_pcjc_sens_derivative_w', type=float, default=None)
    p.add_argument('--mlp_pcjc_sens_pcjc_w', type=float, default=None)
    p.add_argument('--mlp_pcjc_calib_output_w', type=float, default=1.5)
    p.add_argument('--mlp_pcjc_calib_pde_w', type=float, default=0.5)
    p.add_argument('--mlp_pcjc_calib_derivative_w', type=float, default=0.75)
    p.add_argument('--mlp_pcjc_calib_boundary_w', type=float, default=0.5)
    p.add_argument('--mlp_pcjc_calib_pcjc_w', type=float, default=1.0)
    p.add_argument('--mlp_pcjc_snapshot_output_slack', type=float, default=0.05)
    p.add_argument('--mlp_pcjc_reconstruction_w', type=float, default=1.0)
    p.add_argument('--mlp_pcjc_direction_w', type=float, default=1.0)
    p.add_argument('--mlp_pcjc_hidden_min_bits', type=int, default=3)
    p.add_argument('--mlp_pcjc_first_layer_min_bits', type=int, default=8)
    p.add_argument('--mlp_pcjc_last_layer_min_bits', type=int, default=8)
    p.add_argument('--mlp_pcjc_allow_two_bit', action='store_true')
    p.add_argument('--mlp_pcjc_reconstruction_steps', type=int, default=250)
    p.add_argument('--mlp_pcjc_structure_steps', type=int, default=500)
    p.add_argument('--mlp_pcjc_validation_batches', type=int, default=2)
    p.add_argument('--pcjc_n_points', type=int, default=192)
    p.add_argument('--pcjc_n_boundary', type=int, default=96)
    p.add_argument('--pcjc_ridge', type=float, default=1e-5)
    p.add_argument('--pcjc_max_spatial_order_extra', type=int, default=1)
    p.add_argument('--pcjc_max_poly_degree', type=int, default=2)
    p.add_argument('--no_pcjc_dimension_filter', dest='pcjc_use_dimension_filter', action='store_false')
    p.set_defaults(pcjc_use_dimension_filter=True)
    p.add_argument('--no_pcjc_symmetry_filter', dest='pcjc_use_symmetry_filter', action='store_false')
    p.set_defaults(pcjc_use_symmetry_filter=True)
    p.add_argument('--no_pcjc_conservation_filter', dest='pcjc_use_conservation_filter', action='store_false')
    p.set_defaults(pcjc_use_conservation_filter=True)
    p.add_argument('--pcjc_disable_length_scale_closure', dest='pcjc_allow_length_scale_closure', action='store_false')
    p.set_defaults(pcjc_allow_length_scale_closure=True)
    p.add_argument('--pcjc_max_param_dim_power', type=int, default=2)
    p.add_argument('--pcjc_max_length_scale_power', type=int, default=4)
    p.add_argument('--pcjc_symmetry_profile', type=str, default='auto', choices=['auto', 'none', 'local_translation'])
    p.add_argument('--pcjc_conservation_profile', type=str, default='auto', choices=['auto', 'none', 'flux_divergence'])
    p.add_argument('--pcjc_allowed_w', type=float, default=0.25)
    p.add_argument('--pcjc_forbidden_w', type=float, default=1.0)
    p.add_argument('--pcjc_perp_w', type=float, default=1.0)
    p.add_argument('--pcjc_boundary_w', type=float, default=0.1)
    p.add_argument('--pcjc_weight_profile', type=str, default='auto',
                   choices=['auto', 'manual', 'coefficient_drift', 'fixed_coefficients'],
                   help=('PCJC signature weights. auto keeps the original Burgers coefficient-drift '
                         'profile and uses fixed-coefficient weights for other manufactured benchmarks; '
                         'manual uses --pcjc_*_w values directly.'))
    p.add_argument('--pcjc_hutchinson_samples', type=int, default=8)
    p.add_argument('--pcjc_lowrank_rank', type=int, default=4)
    p.add_argument('--pcjc_sensitivity_lambda', type=float, default=0.5)
    p.add_argument('--pcjc_direction_lambda', type=float, default=1.0)
    p.add_argument('--pcjc_first_layer_min_bits', type=int, default=0,
                   help='Optional minimum bit-width for the first Linear layer in PCJC bit allocation; 0 disables.')
    p.add_argument('--pcjc_last_layer_min_bits', type=int, default=0,
                   help='Optional minimum bit-width for the last Linear layer in PCJC bit allocation; 0 disables.')

    p.add_argument('--calib_steps', type=int, default=500)
    p.add_argument('--calib_lr', type=float, default=5e-3)
    p.add_argument('--pcjc_calib_mode', type=str, default='output', choices=['output', 'structure'],
                   help='Calibration objective for pcjc_output variants. output preserves legacy distillation-only calibration; structure adds PDE/PCJC penalties.')
    p.add_argument('--pcjc_calib_distill_w', type=float, default=1.0)
    p.add_argument('--pcjc_calib_pde_w', type=float, default=0.1)
    p.add_argument('--pcjc_calib_pde_match_w', type=float, default=0.0)
    p.add_argument('--pcjc_calib_boundary_w', type=float, default=0.05)
    p.add_argument('--pcjc_calib_pcjc_w', type=float, default=0.1)
    p.add_argument('--pcjc_calib_clip_w', type=float, default=1e-5)
    p.add_argument('--no_pcjc_calib_normalize', dest='pcjc_calib_normalize', action='store_false')
    p.set_defaults(pcjc_calib_normalize=True)
    p.add_argument('--methods', type=str,
                   default='fp32,tc_qat,pde_qat,pcjc_output',
                   help=("Comma-separated methods to run. Available: fp32,tc_qat,pde_qat,awq_pde,standard,"
                         "output,pcjc,pcjc_output,pcjc_boundary,pcjc_boundary_output,"
                         "cpn,cpn_output,psc,woqq,vnq. Default compares the paper-faithful QAT baseline "
                         "against PDE-QAT and PCJC+OutputCalib. Aliases: tensorcompress,paper -> tc_qat; qatpde -> pde_qat."))
    # Backward-compatible toggles. These only add methods to --methods.
    p.add_argument('--run_output_calib', action='store_true')
    p.add_argument('--run_psc_loss_baseline', action='store_true')
    p.add_argument('--run_cpn_output_calib', action='store_true')
    p.add_argument('--quantize_first_layer', action='store_true', default=True,
                   help='Global default: quantize the first Linear layer for methods that do not override it.')
    p.add_argument('--no_quantize_first_layer', dest='quantize_first_layer', action='store_false')
    p.add_argument('--quantize_last_layer', action='store_true', default=True,
                   help='Global default: quantize the last Linear layer for methods that do not override it.')
    p.add_argument('--no_quantize_last_layer', dest='quantize_last_layer', action='store_false')

    p.add_argument('--standard_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--standard_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--output_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--output_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--psc_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--psc_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--cpn_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--cpn_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--pcjc_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--pcjc_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--tc_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--tc_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--pde_qat_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--pde_qat_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--awq_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--awq_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--woqq_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--woqq_quantize_last_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--vnq_quantize_first_layer', type=int, choices=[0, 1], default=None)
    p.add_argument('--vnq_quantize_last_layer', type=int, choices=[0, 1], default=None)

    p.add_argument('--tc_weight_bits', type=int, default=8)
    p.add_argument('--tc_activation_bits', type=int, default=8)
    p.add_argument('--tc_gradient_bits', type=int, default=12)
    p.add_argument('--tc_block_size', type=int, default=4)
    p.add_argument('--tc_qat_steps', type=int, default=None, help='Training steps for Tensor-Compressed QAT; default equals --train_steps.')
    p.add_argument('--tc_qat_lr', type=float, default=None, help='Learning rate for Tensor-Compressed QAT; default equals --train_lr.')
    p.add_argument('--tc_qat_init', type=str, default='random', choices=['random', 'fp32'],
                   help='random is closest to paper training; fp32 initializes QAT from the FP32 teacher for an optional fine-tuning comparison.')
    p.add_argument('--tc_qat_checkpoint', type=str, default='tensorcompress_qat_burgers.pt')
    p.add_argument('--force_tc_qat_train', action='store_true')
    p.add_argument('--pde_qat_bits', type=int, default=None,
                   help='If set, use this bit-width for both PDE-QAT weights and activations.')
    p.add_argument('--pde_qat_weight_bits', type=int, default=4)
    p.add_argument('--pde_qat_activation_bits', type=int, default=8)
    p.add_argument('--pde_qat_steps', type=int, default=None,
                   help='QAT fine-tuning steps for PDE-QAT; default equals --calib_steps.')
    p.add_argument('--pde_qat_lr', type=float, default=1e-4,
                   help="QAT fine-tuning learning rate for PDE-QAT, matching the paper\'s smaller QAT LR.")
    p.add_argument('--pde_qat_calib_batches', type=int, default=20,
                   help='Number of calibration batches used to initialize PDE-QAT activation ranges.')
    p.add_argument('--pde_qat_range_reg', type=float, default=1e-6)
    p.add_argument('--pde_qat_checkpoint', type=str, default='pde_qat_burgers.pt')
    p.add_argument('--force_pde_qat_train', action='store_true')
    p.add_argument('--pde_qat_quantize_first_last', action='store_true',
                   help='Legacy alias: quantize both first and last layers for PDE-QAT.')
    p.add_argument('--awq_bits', type=int, default=4)
    p.add_argument('--awq_group_size', type=int, default=128)
    p.add_argument('--awq_calib_batches', type=int, default=8)
    p.add_argument('--awq_calib_batch', type=int, default=512)
    p.add_argument('--awq_search_grid', type=int, default=20)
    p.add_argument('--awq_clip_grid', type=int, default=10)
    p.add_argument('--awq_clip_min', type=float, default=0.5)
    p.add_argument('--awq_mse_w', type=float, default=1.0)
    p.add_argument('--awq_pde_w', type=float, default=0.1)
    p.add_argument('--awq_boundary_w', type=float, default=0.0)
    p.add_argument('--awq_pde_checkpoint', type=str, default='awq_pde_burgers.pt')
    p.add_argument('--force_awq_pde', action='store_true')
    p.add_argument('--woqq_n_points', type=int, default=192)
    p.add_argument('--woqq_n_boundary', type=int, default=96)
    p.add_argument('--woqq_fourier_modes', type=int, default=4)
    p.add_argument('--woqq_temporal_modes', type=int, default=2)
    p.add_argument('--woqq_local_probes', type=int, default=16)
    p.add_argument('--woqq_local_sigma_x', type=float, default=0.04)
    p.add_argument('--woqq_local_sigma_t', type=float, default=0.10)
    p.add_argument('--woqq_hutchinson_samples', type=int, default=8)
    p.add_argument('--woqq_lowrank_rank', type=int, default=4)
    p.add_argument('--woqq_sensitivity_lambda', type=float, default=0.5)
    p.add_argument('--woqq_direction_lambda', type=float, default=1.0)
    p.add_argument('--woqq_lambda_out', type=float, default=1.0)
    p.add_argument('--woqq_lambda_weak', type=float, default=0.1)
    p.add_argument('--woqq_lambda_clip', type=float, default=1e-5)
    p.add_argument('--woqq_calib_steps', type=int, default=500)
    p.add_argument('--woqq_calib_lr', type=float, default=5e-3)
    p.add_argument('--woqq_calib_batch', type=int, default=1024)
    p.add_argument('--no_woqq_global_probes', dest='woqq_include_global', action='store_false')
    p.set_defaults(woqq_include_global=True)
    p.add_argument('--no_woqq_lowfreq_probes', dest='woqq_include_lowfreq', action='store_false')
    p.set_defaults(woqq_include_lowfreq=True)
    p.add_argument('--no_woqq_local_probes', dest='woqq_include_local', action='store_false')
    p.set_defaults(woqq_include_local=True)
    p.add_argument('--no_woqq_boundary_probes', dest='woqq_include_boundary', action='store_false')
    p.set_defaults(woqq_include_boundary=True)
    p.add_argument('--no_woqq_observable_normalize', dest='woqq_normalize_observables', action='store_false')
    p.set_defaults(woqq_normalize_observables=True)
    p.add_argument('--no_woqq_calib_normalize', dest='woqq_normalize_calibration_losses', action='store_false')
    p.set_defaults(woqq_normalize_calibration_losses=True)
    p.add_argument('--vnq_n_points', type=int, default=192)
    p.add_argument('--vnq_n_boundary', type=int, default=96)
    p.add_argument('--vnq_ridge', type=float, default=1e-5)
    p.add_argument('--vnq_max_spatial_order_extra', type=int, default=1)
    p.add_argument('--vnq_max_poly_degree', type=int, default=2)
    p.add_argument('--vnq_stability_profile', type=str, default='auto',
                   choices=['auto', 'spectral', 'local_fourier', 'von_neumann', 'symbolic', 'conservative'],
                   help='VNQ stability certificate profile. auto/spectral use sampled Fourier wave-vector certificates.')
    p.add_argument('--vnq_wave_modes', type=int, default=16,
                   help='Maximum integer Fourier mode per spatial axis sampled by the VNQ stability certificate.')
    p.add_argument('--vnq_stability_tol', type=float, default=1e-6,
                   help='Stable certificate tolerance: max Re(lambda) <= tol for evolution, coercivity >= tol for elliptic PDEs.')
    p.add_argument('--vnq_neutral_tol', type=float, default=1e-4,
                   help='Neutral band for near-marginal sampled VNQ stability certificates.')
    p.add_argument('--vnq_coefficient_tol', type=float, default=1e-10,
                   help='Coefficient magnitude below which a candidate is treated as inactive in VNQ certificate splitting.')
    p.add_argument('--vnq_coefficient_bound', type=float, default=1e6,
                   help='Reject VNQ candidate combinations with coefficients above this magnitude as unstable.')
    p.add_argument('--vnq_max_subset_candidates', type=int, default=12,
                   help='Maximum active candidate count for exhaustive stable-subset search; larger sets use greedy certification.')
    p.add_argument('--vnq_allowed_w', type=float, default=0.25)
    p.add_argument('--vnq_stable_w', type=float, default=0.5)
    p.add_argument('--vnq_neutral_w', type=float, default=1.0)
    p.add_argument('--vnq_unstable_w', type=float, default=2.0)
    p.add_argument('--vnq_perp_w', type=float, default=2.0)
    p.add_argument('--vnq_boundary_w', type=float, default=0.1)
    p.add_argument('--vnq_hutchinson_samples', type=int, default=8)
    p.add_argument('--vnq_lowrank_rank', type=int, default=4)
    p.add_argument('--vnq_sensitivity_lambda', type=float, default=0.5)
    p.add_argument('--vnq_direction_lambda', type=float, default=1.0)
    p.add_argument('--vnq_lambda_out', type=float, default=1.0)
    p.add_argument('--vnq_lambda_signature', type=float, default=0.1)
    p.add_argument('--vnq_lambda_clip', type=float, default=1e-5)
    p.add_argument('--vnq_calib_steps', type=int, default=500)
    p.add_argument('--vnq_calib_lr', type=float, default=5e-3)
    p.add_argument('--vnq_calib_batch', type=int, default=1024)
    p.add_argument('--vnq_alternating', action='store_true',
                   help='Use Alter-VNQ: alternate VNQ bit allocation and alpha optimization.')
    p.add_argument('--vnq_alternating_rounds', type=int, default=2,
                   help='Maximum number of Alter-VNQ bit/alpha alternating rounds when --vnq_alternating is set.')
    p.add_argument('--vnq_alternating_until_converged', action='store_true',
                   help='Stop Alter-VNQ early when both bit allocation and alpha values converge.')
    p.add_argument('--vnq_alternating_alpha_tol', type=float, default=1e-3,
                   help='Relative max-alpha-change tolerance for --vnq_alternating_until_converged.')
    p.add_argument('--no_vnq_signature_normalize', dest='vnq_normalize_signature', action='store_false')
    p.set_defaults(vnq_normalize_signature=True)
    p.add_argument('--no_vnq_boundary', dest='vnq_include_boundary', action='store_false')
    p.set_defaults(vnq_include_boundary=True)
    p.add_argument('--no_vnq_calib_normalize', dest='vnq_normalize_calibration_losses', action='store_false')
    p.set_defaults(vnq_normalize_calibration_losses=True)
    p.add_argument('--tc_sigma', type=float, default=1e-2)
    p.add_argument('--tc_se_samples', type=int, default=16)
    p.add_argument('--tc_stein_diag_points', type=int, default=512)
    p.add_argument('--tc_stein_diag_samples', type=int, default=16)
    p.add_argument('--timing_batch', type=int, default=4096,
                   help='Batch size used for pure forward/inference timing.')
    p.add_argument('--timing_warmup', type=int, default=20,
                   help='Warmup forward passes before timing inference.')
    p.add_argument('--timing_repeats', type=int, default=100,
                   help='Repeated forward passes for inference timing.')
    p.add_argument('--poseidon_model_id', type=str, default='camlab-ethz/Poseidon-L')
    p.add_argument('--poseidon_grid_size', type=int, default=128)
    p.add_argument('--poseidon_eval_grid_size', type=int, default=64,
                   help='Poseidon-only evaluation grid size for expensive grid-operator runs; metric names stay unchanged.')
    p.add_argument('--poseidon_time_slices', type=int, default=4,
                   help='Poseidon-only number of time slices for time-dependent grid adapters.')
    p.add_argument('--poseidon_dtype', type=str, default='float16',
                   choices=['float32', 'fp32', 'float16', 'fp16', 'bfloat16', 'bf16'])
    p.add_argument('--poseidon_trainable_scope', type=str, default='recovery',
                   help='Poseidon fine-tuning scope: none, recovery, embedding_recovery, residual_recovery, or all.')
    p.add_argument('--poseidon_quant_scope', type=str, default='recovery',
                   help='Poseidon quantization scope: recovery, embedding_recovery, residual_recovery, attention, all, or comma-separated name tokens.')
    p.add_argument('--poseidon_qat_quant_scope', type=str, default='recovery',
                   help='Poseidon quantization scope used only by QAT baselines. PCJC can still use --poseidon_quant_scope all.')
    p.add_argument('--poseidon_max_quant_layers', type=int, default=None,
                   help='Optional cap on selected Poseidon quantization layers for memory-limited runs.')
    p.add_argument('--poseidon_parallel', type=str, default='none', choices=['none', 'data_parallel', 'fsdp'],
                   help='Poseidon-only multi-GPU mode. data_parallel uses torch.nn.DataParallel; fsdp is for torchrun teacher training.')
    p.add_argument('--poseidon_gpu_ids', type=str, default='',
                   help='Comma-separated CUDA device ids for --poseidon_parallel data_parallel. Empty means all visible GPUs.')
    p.add_argument('--poseidon_teacher_only', action='store_true',
                   help='Poseidon-only mode: train/load and save the FP32 teacher checkpoint, then exit before quantized methods.')
    p.add_argument('--poseidon_fsdp_min_num_params', type=int, default=10000000,
                   help='Minimum submodule parameter count for Poseidon FSDP auto-wrapping.')
    p.add_argument('--poseidon_fsdp_cpu_offload', action='store_true',
                   help='Enable FSDP parameter CPU offload for very tight GPU memory budgets.')
    p.add_argument('--poseidon_fsdp_activation_checkpointing', action='store_true',
                   help='Apply activation checkpointing to large FSDP-wrapped Poseidon submodules.')
    p.add_argument('--poseidon_direction_max_params', type=int, default=2000000,
                   help='Max flattened gradient size per Poseidon layer for storing low-rank direction banks.')
    p.add_argument('--poseidon_train_steps', type=int, default=0,
                   help='Poseidon FP32 fine-tuning steps. Default 0 loads pretrained weights plus recovery head without fine-tuning.')
    p.add_argument('--poseidon_train_lr', type=float, default=1e-4)
    p.add_argument('--poseidon_batch', type=int, default=128)
    p.add_argument('--poseidon_local_files_only', action='store_true',
                   help='Load Poseidon/scOT files only from the local HuggingFace cache.')
    p.add_argument('--poseidon_allow_random_init', action='store_true',
                   help='Allow random ScOT initialization if pretrained Poseidon-L cannot be loaded. Intended only for smoke tests.')
    p.add_argument('--require_fp32_teacher', action='store_true',
                   help='For Poseidon quantized methods, require a float32 teacher and either an existing FP32 checkpoint or positive FP32 train steps.')
    p.add_argument('--output_json', type=str, default='pcjc_ptq_burgers_results.json')
    p.add_argument('--config', type=str, default=str(DEFAULT_CONFIG_PATH),
                   help='JSON config file. CLI arguments override config values. Use --config none to disable config loading.')
    return p



def _load_config_file(path: str) -> Dict[str, object]:
    if not path or str(path).lower() in {'none', 'null'}:
        return {}
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f'Config file not found: {config_path}')
    with config_path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f'Config must be a JSON object: {config_path}')
    return data


def _provided_cli_dests(parser: argparse.ArgumentParser, argv: Optional[Sequence[str]]) -> set:
    tokens = list(sys.argv[1:] if argv is None else argv)
    provided = set()
    for action in parser._actions:
        for option in action.option_strings:
            if any(tok == option or tok.startswith(option + '=') for tok in tokens):
                provided.add(action.dest)
                break
    return provided


def _apply_config(args: argparse.Namespace, parser: argparse.ArgumentParser,
                  config: Dict[str, object], argv: Optional[Sequence[str]]) -> argparse.Namespace:
    provided = _provided_cli_dests(parser, argv)
    valid_dests = {action.dest for action in parser._actions}
    unknown = sorted(k for k in config.keys() if k not in valid_dests and k != 'config')
    if unknown:
        raise ValueError(f'Unknown config keys: {unknown}')
    for key, value in config.items():
        if key == 'config' or key in provided:
            continue
        setattr(args, key, value)
    args.model_arch = normalize_model_arch(args.model_arch)
    if args.model_arch == 'siren':
        if 'width' not in provided:
            args.width = 512
        if 'depth' not in provided:
            args.depth = 5
    if str(args.device).lower() == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return args


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = _load_config_file(args.config)
    return _apply_config(args, parser, config, argv)
