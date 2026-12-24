"""Top-level experiment orchestration used by main.py."""

from pathlib import Path

from ._common import *
from .baselines_awq_pde import AWQPDEConfig, AWQPDEMLP, build_awq_pde_model
from .baselines_cpn import StructureConfig, physics_structure_vector
from .baselines_pde_qat import PDEQATMLP, calibrate_pde_qat_activation_ranges, train_pde_qat_burgers
from .baselines_tensorcompress import TensorCompressQATMLP, tensorcompress_stein_residual_mse, train_tensorcompress_qat_burgers
from .baselines_vnq import VNQConfig, build_alternating_vnq_model, build_vnq_model
from .baselines_woqq import WOQQConfig, build_woqq_model
from .bit_allocation import channel_noise_table, channelwise_physics_bit_allocation, print_channel_bit_summary, select_channel_alphas_by_grid
from .calibration import CalibrationWeights, calibrate_quant_ranges
from .evaluation import benchmark_forward_time, evaluate_model, print_metrics_table
from .models import create_coordinate_model, normalize_model_arch, train_fp32_pinn
from .mlp_pcjc.config import resolve_mlp_pcjc_variant
from .pcjc import JetCodebookConfig, PCJCWeights, PDECodebookGenerator
from .physics import create_physics, normalize_equation_name
from .quantization import ChannelQuantMLP, make_uniform_channel_quant_model
from .sensitivity import DirectionInfo, estimate_channel_sensitivity_and_directions, linear_weight_params_with_names
from .utils import add_timing, elapsed_since, freeze_module, parse_float_list, parse_int_list, safe_mkdir_for_file, set_seed, sync_time

def tensor_list_to_python(xs: Sequence[torch.Tensor]) -> List[List[float]]:
    return [[float(v) for v in x.detach().cpu().tolist()] for x in xs]


def direction_info_to_jsonable(direction_infos: Sequence[DirectionInfo]) -> List[Dict[str, object]]:
    return [{'directions_shape': list(d.directions.shape),
             'singular_values': [float(x) for x in d.singular_values.detach().cpu().tolist()]}
            for d in direction_infos]


def resolve_layer_quant_policy(args: argparse.Namespace, prefix: str) -> Tuple[bool, bool]:
    first_override = getattr(args, f'{prefix}_quantize_first_layer', None)
    last_override = getattr(args, f'{prefix}_quantize_last_layer', None)
    q_first = bool(args.quantize_first_layer) if first_override is None else bool(first_override)
    q_last = bool(args.quantize_last_layer) if last_override is None else bool(last_override)
    return q_first, q_last


def pcjc_calibration_weights_from_args(args: argparse.Namespace) -> CalibrationWeights:
    return CalibrationWeights(
        distill=float(args.pcjc_calib_distill_w),
        pde_abs=float(args.pcjc_calib_pde_w),
        pde_match=float(args.pcjc_calib_pde_match_w),
        boundary=float(args.pcjc_calib_boundary_w),
        pcjc=float(args.pcjc_calib_pcjc_w),
        clip_reg=float(args.pcjc_calib_clip_w),
        normalize=bool(args.pcjc_calib_normalize),
    )


def _equation_scoped_artifact(path: str, equation: str) -> str:
    if equation == 'burgers':
        return path
    p = Path(path)
    name = p.name
    if 'burgers' not in name:
        return path
    return str(p.with_name(name.replace('burgers', equation)))


def _model_scoped_artifact(path: str, equation: str, model_arch: str) -> str:
    scoped = _equation_scoped_artifact(path, equation)
    arch = normalize_model_arch(model_arch)
    if arch == 'mlp':
        return scoped
    p = Path(scoped)
    if f'_{arch}_' in f'_{p.stem}_':
        return scoped
    return str(p.with_name(f'{p.stem}_{arch}{p.suffix}'))


def build_coordinate_model(args: argparse.Namespace, physics: object) -> nn.Module:
    return create_coordinate_model(
        model_arch=args.model_arch,
        width=args.width,
        depth=args.depth,
        input_dim=physics.input_dim,
        output_dim=physics.output_dim,
        fourier_features=args.fourier_features,
        fourier_sigma=args.fourier_sigma,
        siren_omega0=args.siren_omega0,
        pirate_alpha_init=args.pirate_alpha_init,
    )


def resolve_pcjc_weight_profile(args: argparse.Namespace, physics: object) -> Tuple[str, PCJCWeights, PCJCWeights]:
    default_weights = (0.25, 1.0, 1.0, 0.1)
    requested_weights = (
        float(args.pcjc_allowed_w),
        float(args.pcjc_forbidden_w),
        float(args.pcjc_perp_w),
        float(args.pcjc_boundary_w),
    )
    profile = str(getattr(args, 'pcjc_weight_profile', 'auto'))
    if profile == 'auto':
        if requested_weights != default_weights:
            profile = 'manual'
        else:
            profile = str(getattr(physics, 'default_pcjc_weight_profile', 'fixed_coefficients'))

    if profile == 'manual':
        allowed, forbidden, perp, boundary = requested_weights
    elif profile == 'coefficient_drift':
        # Original Burgers prior: coefficient-tangent drift is less damaging than
        # forbidden structured or unstructured residual components.
        allowed, forbidden, perp, boundary = default_weights
    elif profile == 'fixed_coefficients':
        # Manufactured benchmarks evaluate against fixed PDE coefficients, so the
        # parameter-tangent direction should be protected as a first-class residual
        # direction rather than treated as cheap coefficient drift.
        allowed, forbidden, perp, boundary = (1.0, 2.0, 2.0, 1.0)
    else:
        raise ValueError(f'Unsupported pcjc_weight_profile={profile}')

    pcjc_weights = PCJCWeights(allowed=allowed, forbidden=forbidden, perp=perp, boundary=0.0)
    pcjc_boundary_weights = PCJCWeights(allowed=allowed, forbidden=forbidden, perp=perp, boundary=boundary)
    return profile, pcjc_weights, pcjc_boundary_weights


def resolve_experiment_pcjc_variant(args: argparse.Namespace) -> str:
    return resolve_mlp_pcjc_variant(
        getattr(args, 'pcjc_variant', 'auto'),
        getattr(args, 'model_backend', 'mlp'),
        getattr(args, 'model_arch', 'mlp'),
    )


def maybe_build_adaptive_pcjc_v2(resolved_variant: str, **kwargs: object) -> Optional[object]:
    if resolved_variant not in {'mlp_v2', 'fourier_v2', 'pirate_v2', 'siren_v2'}:
        return None
    from .mlp_pcjc.pipeline import build_mlp_pcjc_v2
    return build_mlp_pcjc_v2(resolved_variant=resolved_variant, **kwargs)


def maybe_build_mlp_pcjc_v2(resolved_variant: str, **kwargs: object) -> Optional[object]:
    """Backward-compatible alias for callers/tests from the original MLP-v2 path."""
    return maybe_build_adaptive_pcjc_v2(resolved_variant, **kwargs)


def run_experiment(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(args.seed)
    device = torch.device(args.device)
    print(f'Using {device}')
    args.equation = normalize_equation_name(args.equation)
    args.model_arch = normalize_model_arch(getattr(args, 'model_arch', 'mlp'))
    pcjc_variant_resolved = resolve_experiment_pcjc_variant(args)
    physics = create_physics(args.equation)
    args.checkpoint = _model_scoped_artifact(args.checkpoint, args.equation, args.model_arch)
    args.tc_qat_checkpoint = _model_scoped_artifact(args.tc_qat_checkpoint, args.equation, args.model_arch)
    args.pde_qat_checkpoint = _model_scoped_artifact(args.pde_qat_checkpoint, args.equation, args.model_arch)
    args.awq_pde_checkpoint = _model_scoped_artifact(args.awq_pde_checkpoint, args.equation, args.model_arch)
    args.output_json = _model_scoped_artifact(args.output_json, args.equation, args.model_arch)
    print(f'Equation: {physics.name} input_dim={physics.input_dim} output_dim={physics.output_dim}')
    print(f'Model architecture: {args.model_arch} width={args.width} depth={args.depth}')
    print(f'PCJC variant: requested={args.pcjc_variant} resolved={pcjc_variant_resolved}')
    print(f'Args: {vars(args)}')

    fp_model = build_coordinate_model(args, physics).to(device)
    if os.path.exists(args.checkpoint) and not args.force_train:
        fp_model.load_state_dict(torch.load(args.checkpoint, map_location=device))
        print(f'Loaded FP32 checkpoint: {args.checkpoint}')
    else:
        train_fp32_pinn(fp_model, physics, device, args.train_steps, args.batch, args.train_lr,
                        args.fp32_pde_w, args.fp32_bc_w)
        safe_mkdir_for_file(args.checkpoint)
        torch.save(fp_model.state_dict(), args.checkpoint)
        print(f'Saved FP32 checkpoint: {args.checkpoint}')
    fp_model.eval()
    freeze_module(fp_model)

    requested_methods = {m.strip().lower() for m in args.methods.split(',') if m.strip()}
    if args.run_output_calib:
        requested_methods.add('output')
    if args.run_psc_loss_baseline:
        requested_methods.add('psc')
    if args.run_cpn_output_calib:
        requested_methods.add('cpn_output')

    aliases = {
        'tc': 'tc_qat',
        'tensorcompress': 'tc_qat',
        'tensor-compress': 'tc_qat',
        'tensor_compress': 'tc_qat',
        'paper': 'tc_qat',
        'pde-qat': 'pde_qat',
        'pdeqat': 'pde_qat',
        'qatpde': 'pde_qat',
        'qat-pde': 'pde_qat',
        'awq': 'awq_pde',
        'awq-pde': 'awq_pde',
        'awqpde': 'awq_pde',
        'wogq': 'woqq',
        'weak_observable': 'woqq',
        'weak-observable': 'woqq',
        'weak_quant': 'woqq',
        'weak-quant': 'woqq',
        'von_neumann': 'vnq',
        'von-neumann': 'vnq',
        'von_neumann_quantization': 'vnq',
        'von-neumann-quantization': 'vnq',
        'pcjc-calibration': 'pcjc_output',
        'pcjc_calibration': 'pcjc_output',
        'pcjc+outputcalib': 'pcjc_output',
        'pcjc_outputcalib': 'pcjc_output',
        'pcjc+boundary': 'pcjc_boundary',
        'pcjc+outputcalib+boundary': 'pcjc_boundary_output',
        'pcjc_boundary_outputcalib': 'pcjc_boundary_output',
        'outputcalib': 'output',
        'standard-4bit': 'standard',
        'standard4': 'standard',
    }
    requested_methods = {aliases.get(m, m) for m in requested_methods}
    valid_methods = {
        'fp32', 'tc_qat', 'pde_qat', 'awq_pde', 'standard', 'output', 'pcjc', 'pcjc_output',
        'pcjc_boundary', 'pcjc_boundary_output', 'cpn', 'cpn_output', 'psc', 'woqq', 'vnq'
    }
    unknown = sorted(requested_methods - valid_methods)
    if unknown:
        raise ValueError(f'Unknown methods in --methods: {unknown}. Valid methods: {sorted(valid_methods)}')
    if not requested_methods:
        raise ValueError('No methods selected. Use --methods fp32,tc_qat,pde_qat,pcjc_output for the default comparison.')
    print(f'Running selected methods only: {sorted(requested_methods)}')
    layer_quant_policy = {
        'standard': resolve_layer_quant_policy(args, 'standard'),
        'output': resolve_layer_quant_policy(args, 'output'),
        'psc': resolve_layer_quant_policy(args, 'psc'),
        'cpn': resolve_layer_quant_policy(args, 'cpn'),
        'pcjc': resolve_layer_quant_policy(args, 'pcjc'),
        'tc_qat': resolve_layer_quant_policy(args, 'tc'),
        'pde_qat': resolve_layer_quant_policy(args, 'pde_qat'),
        'awq_pde': resolve_layer_quant_policy(args, 'awq'),
        'woqq': resolve_layer_quant_policy(args, 'woqq'),
        'vnq': resolve_layer_quant_policy(args, 'vnq'),
    }
    if args.pde_qat_quantize_first_last:
        layer_quant_policy['pde_qat'] = (True, True)
    print('First/last Linear quantization policy:')
    for k, (q_first, q_last) in layer_quant_policy.items():
        print(f'  {k:10s}: first={q_first}, last={q_last}')

    bit_choices = parse_int_list(args.bit_choices)
    alpha_grid = parse_float_list(args.alpha_grid)
    noise_tables = channel_noise_table(fp_model, bit_choices)

    timings: Dict[str, Dict[str, float]] = {}
    global_timings: Dict[str, float] = {}

    need_cpn = any(m in requested_methods for m in ['cpn', 'cpn_output'])
    need_pcjc = any(m in requested_methods for m in ['pcjc', 'pcjc_output'])
    need_pcjc_boundary = any(m in requested_methods for m in ['pcjc_boundary', 'pcjc_boundary_output'])
    need_any_pcjc_method = need_pcjc or need_pcjc_boundary

    cpn_setup_time_sec = 0.0
    pcjc_setup_time_sec = 0.0
    pcjc_boundary_setup_time_sec = 0.0

    # The generator is also used for PCJC-aware evaluation metrics. Keeping it enabled
    # makes TensorCompress and PCJC comparable on the same physics-damage metrics.
    pcjc_symmetry_profile = (
        physics.default_pcjc_symmetry_profile
        if args.pcjc_symmetry_profile == 'auto' else args.pcjc_symmetry_profile
    )
    pcjc_conservation_profile = (
        physics.default_pcjc_conservation_profile
        if args.pcjc_conservation_profile == 'auto' else args.pcjc_conservation_profile
    )
    pcjc_cfg = JetCodebookConfig(
        n_points=args.pcjc_n_points,
        n_boundary=args.pcjc_n_boundary,
        ridge=args.pcjc_ridge,
        max_spatial_order_extra=args.pcjc_max_spatial_order_extra,
        max_poly_degree=args.pcjc_max_poly_degree,
        use_dimension_filter=args.pcjc_use_dimension_filter,
        use_symmetry_filter=args.pcjc_use_symmetry_filter,
        use_conservation_filter=args.pcjc_use_conservation_filter,
        allow_length_scale_closure=args.pcjc_allow_length_scale_closure,
        max_param_dim_power=args.pcjc_max_param_dim_power,
        max_length_scale_power=args.pcjc_max_length_scale_power,
        residual_dimension=physics.residual_dimension,
        symmetry_profile=pcjc_symmetry_profile,
        conservation_profile=pcjc_conservation_profile,
    )
    pcjc_weight_profile, pcjc_weights, pcjc_boundary_weights = resolve_pcjc_weight_profile(args, physics)
    print(f'PCJC weight profile: {pcjc_weight_profile} -> {asdict(pcjc_boundary_weights)}')
    pcjc_eval_weights = pcjc_boundary_weights
    pcjc_generator = PDECodebookGenerator(physics, pcjc_cfg)

    xt_probe = physics.pcjc_sample_interior(min(64, args.pcjc_n_points), device)
    pcjc_info = pcjc_generator.decompose_residual(fp_model, xt_probe)
    print('\n=== PCJC generated codebook ===')
    print('Allowed tangent columns from PDE parameters:', pcjc_info['A_names'])
    print('Candidate jet columns after filters:', pcjc_info['C_names'])
    print('PCJC filter report:', json.dumps(pcjc_info['filter_report'], indent=2))
    print(f"allowed_dim={pcjc_info['A'].shape[1]}, candidate_dim={pcjc_info['C'].shape[1]}")

    layer_names = [name for name, _ in linear_weight_params_with_names(fp_model)]
    structure_cfg = StructureConfig(n_pde=args.sens_n_pde, n_bc=args.sens_n_bc,
                                    n_spec_x=args.sens_n_spec_x, n_spec_t=args.sens_n_spec_t)

    mlp_pcjc_v2_result = None
    if need_any_pcjc_method:
        mlp_pcjc_v2_result = maybe_build_adaptive_pcjc_v2(
            pcjc_variant_resolved,
            teacher=fp_model,
            physics=physics,
            device=device,
            requested_methods=requested_methods,
            generator=pcjc_generator,
            pcjc_weights=pcjc_weights,
            pcjc_boundary_weights=pcjc_boundary_weights,
            bit_choices=bit_choices,
            alpha_grid=alpha_grid,
            target_avg_bits=args.target_avg_bits,
            args=args,
        )

    cpn_channel_sens = None
    cpn_direction_infos = None
    cpn_alloc = None
    cpn_bits_by_layer = None
    cpn_alpha_by_layer = None
    if need_cpn:
        cpn_setup_start = sync_time(device)
        print('\n=== Estimating CPN directions because CPN method was selected ===')
        cpn_est = estimate_channel_sensitivity_and_directions(
            fp_model,
            signal_fn=lambda: physics_structure_vector(fp_model, physics, device, structure_cfg),
            hutchinson_samples=args.hutchinson_samples,
            lowrank_rank=args.lowrank_rank,
            normalize_channel_sens=True,
        )
        layer_names = cpn_est['layer_names']
        cpn_channel_sens = cpn_est['channel_sensitivity']
        cpn_direction_infos = cpn_est['direction_infos']
        cpn_alloc = channelwise_physics_bit_allocation(fp_model, cpn_channel_sens, noise_tables, bit_choices, args.target_avg_bits)
        cpn_bits_by_layer = cpn_alloc['bits_by_layer']
        print_channel_bit_summary('CPN-PTQ', layer_names, cpn_bits_by_layer, cpn_channel_sens)
        cpn_alpha_by_layer = select_channel_alphas_by_grid(
            fp_model, cpn_bits_by_layer, cpn_channel_sens, cpn_direction_infos,
            alpha_grid, args.sensitivity_lambda, args.direction_lambda, device
        )
        cpn_setup_time_sec = elapsed_since(cpn_setup_start, device)

    pcjc_channel_sens = None
    pcjc_direction_infos = None
    pcjc_alloc = None
    pcjc_bits_by_layer = None
    pcjc_alpha_by_layer = None
    if need_pcjc and pcjc_variant_resolved == 'legacy':
        pcjc_setup_start = sync_time(device)
        print('\n=== Estimating PCJC directions because PCJC method was selected ===')
        pcjc_est = estimate_channel_sensitivity_and_directions(
            fp_model,
            signal_fn=lambda: pcjc_generator.signature_vector(fp_model, device, pcjc_weights),
            hutchinson_samples=args.pcjc_hutchinson_samples,
            lowrank_rank=args.pcjc_lowrank_rank,
            normalize_channel_sens=True,
            reuse_signal_graph=(
                getattr(physics, 'pcjc_sampling_profile', 'random') == 'deterministic'
            ),
        )
        pcjc_channel_sens = pcjc_est['channel_sensitivity']
        pcjc_direction_infos = pcjc_est['direction_infos']
        pcjc_alloc = channelwise_physics_bit_allocation(
            fp_model,
            pcjc_channel_sens,
            noise_tables,
            bit_choices,
            args.target_avg_bits,
            first_layer_min_bits=args.pcjc_first_layer_min_bits,
            last_layer_min_bits=args.pcjc_last_layer_min_bits,
        )
        pcjc_bits_by_layer = pcjc_alloc['bits_by_layer']
        print_channel_bit_summary('PCJC-PTQ', layer_names, pcjc_bits_by_layer, pcjc_channel_sens)
        pcjc_alpha_by_layer = select_channel_alphas_by_grid(
            fp_model, pcjc_bits_by_layer, pcjc_channel_sens, pcjc_direction_infos,
            alpha_grid, args.pcjc_sensitivity_lambda, args.pcjc_direction_lambda, device
        )
        pcjc_setup_time_sec = elapsed_since(pcjc_setup_start, device)

    pcjc_bc_channel_sens = None
    pcjc_bc_direction_infos = None
    pcjc_bc_alloc = None
    pcjc_bc_bits_by_layer = None
    pcjc_bc_alpha_by_layer = None
    if need_pcjc_boundary and pcjc_variant_resolved == 'legacy':
        pcjc_boundary_setup_start = sync_time(device)
        print('\n=== Estimating PCJC+Boundary directions because boundary-aware PCJC method was selected ===')
        pcjc_bc_est = estimate_channel_sensitivity_and_directions(
            fp_model,
            signal_fn=lambda: pcjc_generator.signature_vector(fp_model, device, pcjc_boundary_weights),
            hutchinson_samples=args.pcjc_hutchinson_samples,
            lowrank_rank=args.pcjc_lowrank_rank,
            normalize_channel_sens=True,
            reuse_signal_graph=(
                getattr(physics, 'pcjc_sampling_profile', 'random') == 'deterministic'
            ),
        )
        pcjc_bc_channel_sens = pcjc_bc_est['channel_sensitivity']
        pcjc_bc_direction_infos = pcjc_bc_est['direction_infos']
        pcjc_bc_alloc = channelwise_physics_bit_allocation(
            fp_model,
            pcjc_bc_channel_sens,
            noise_tables,
            bit_choices,
            args.target_avg_bits,
            first_layer_min_bits=args.pcjc_first_layer_min_bits,
            last_layer_min_bits=args.pcjc_last_layer_min_bits,
        )
        pcjc_bc_bits_by_layer = pcjc_bc_alloc['bits_by_layer']
        print_channel_bit_summary('PCJC+Boundary', layer_names, pcjc_bc_bits_by_layer, pcjc_bc_channel_sens)
        pcjc_bc_alpha_by_layer = select_channel_alphas_by_grid(
            fp_model, pcjc_bc_bits_by_layer, pcjc_bc_channel_sens, pcjc_bc_direction_infos,
            alpha_grid, args.pcjc_sensitivity_lambda, args.pcjc_direction_lambda, device
        )
        pcjc_boundary_setup_time_sec = elapsed_since(pcjc_boundary_setup_start, device)

    # ------------------------- Build and evaluate selected methods only -------------------------
    metrics: Dict[str, Dict[str, float]] = {}

    def evaluate_and_record(method_name: str, model: nn.Module, extra_metrics: Optional[Dict[str, float]] = None) -> None:
        eval_start = sync_time(device)
        out = evaluate_model(model, physics, device, pcjc_generator, pcjc_eval_weights)
        add_timing(timings, method_name, 'evaluation_time_sec', elapsed_since(eval_start, device))

        # Pure deploy-time forward cost. This intentionally excludes evaluation_time_sec,
        # because evaluation contains expensive diagnostic terms such as PDE residual,
        # boundary, mass, spectrum, and PCJC damage decomposition.
        out.update(benchmark_forward_time(
            model, physics, device, batch=args.timing_batch,
            warmup=args.timing_warmup, repeats=args.timing_repeats
        ))
        if hasattr(model, 'first_last_policy'):
            out.update(model.first_last_policy())
        if extra_metrics:
            out.update(extra_metrics)
        out.update(timings.get(method_name, {}))

        # Algorithm total time used in the paper table:
        #   method_preparation_time_sec + inference_total_time_sec
        # It deliberately does NOT include evaluation_time_sec.
        prep_time = float(out.get('method_preparation_time_sec', 0.0))
        infer_time = float(out.get('inference_total_time_sec', 0.0))
        eval_time = float(out.get('evaluation_time_sec', 0.0))
        out['algorithm_total_time_sec'] = prep_time + infer_time
        out['algorithm_full_run_time_sec'] = prep_time + infer_time + eval_time

        metrics[method_name] = out

    if 'fp32' in requested_methods:
        evaluate_and_record('FP32', fp_model)

    if 'standard' in requested_methods:
        standard_start = sync_time(device)
        q_standard = make_uniform_channel_quant_model(fp_model, args.uniform_bits, device,
                                                     quantize_first=layer_quant_policy['standard'][0],
                                                     quantize_last=layer_quant_policy['standard'][1])
        standard_name = f'Standard-{args.uniform_bits}bit'
        add_timing(timings, standard_name, 'method_preparation_time_sec', elapsed_since(standard_start, device))
        evaluate_and_record(standard_name, q_standard)

    if 'tc_qat' in requested_methods:
        tc_name = f'TensorCompress-QAT-SMX-W{args.tc_weight_bits}A{args.tc_activation_bits}G{args.tc_gradient_bits}-SE-DiffQuant'
        tc_prepare_start = sync_time(device)
        if args.tc_qat_init == 'fp32':
            tc_base = copy.deepcopy(fp_model).to(device)
        else:
            tc_base = build_coordinate_model(args, physics).to(device)
        q_tc = TensorCompressQATMLP(
            tc_base,
            weight_bits=args.tc_weight_bits,
            activation_bits=args.tc_activation_bits,
            gradient_bits=args.tc_gradient_bits,
            block_size=args.tc_block_size,
            quantize_activation_grad=True,
            quantize_first=layer_quant_policy['tc_qat'][0],
            quantize_last=layer_quant_policy['tc_qat'][1],
        ).to(device)
        tc_steps = args.train_steps if args.tc_qat_steps is None else int(args.tc_qat_steps)
        tc_lr = args.train_lr if args.tc_qat_lr is None else float(args.tc_qat_lr)
        if os.path.exists(args.tc_qat_checkpoint) and not args.force_tc_qat_train and not args.force_train:
            q_tc.load_state_dict(torch.load(args.tc_qat_checkpoint, map_location=device))
            print(f'Loaded TensorCompress-QAT checkpoint: {args.tc_qat_checkpoint}')
            add_timing(timings, tc_name, 'qat_checkpoint_load_time_sec', elapsed_since(tc_prepare_start, device))
        else:
            train_tensorcompress_qat_burgers(
                q_tc, physics, device, steps=tc_steps, batch=args.batch, lr=tc_lr,
                pde_w=args.fp32_pde_w, bc_w=args.fp32_bc_w,
                sigma=args.tc_sigma, se_samples=args.tc_se_samples, mode='diffquant'
            )
            safe_mkdir_for_file(args.tc_qat_checkpoint)
            torch.save(q_tc.state_dict(), args.tc_qat_checkpoint)
            print(f'Saved TensorCompress-QAT checkpoint: {args.tc_qat_checkpoint}')
            add_timing(timings, tc_name, 'qat_training_time_sec', elapsed_since(tc_prepare_start, device))
        q_tc.eval()
        add_timing(timings, tc_name, 'method_preparation_time_sec', timings[tc_name].get('qat_training_time_sec', timings[tc_name].get('qat_checkpoint_load_time_sec', 0.0)))
        stein_start = sync_time(device)
        stein_diff = tensorcompress_stein_residual_mse(
            q_tc, physics, device, n_points=args.tc_stein_diag_points, sigma=args.tc_sigma,
            samples=args.tc_stein_diag_samples, mode='diffquant'
        )
        stein_diff_time = elapsed_since(stein_start, device)
        stein_start = sync_time(device)
        stein_naive = tensorcompress_stein_residual_mse(
            q_tc, physics, device, n_points=args.tc_stein_diag_points, sigma=args.tc_sigma,
            samples=args.tc_stein_diag_samples, mode='naive'
        )
        stein_naive_time = elapsed_since(stein_start, device)
        evaluate_and_record(tc_name, q_tc, {
            'tc_stein_residual_mse_diffquant': stein_diff,
            'tc_stein_residual_mse_naivequant': stein_naive,
            'tc_stein_diag_diffquant_time_sec': stein_diff_time,
            'tc_stein_diag_naivequant_time_sec': stein_naive_time,
        })

    if 'pde_qat' in requested_methods:
        pde_w_bits = int(args.pde_qat_bits) if args.pde_qat_bits is not None else int(args.pde_qat_weight_bits)
        pde_a_bits = int(args.pde_qat_bits) if args.pde_qat_bits is not None else int(args.pde_qat_activation_bits)
        pde_qat_name = f'PDE-QAT-W{pde_w_bits}A{pde_a_bits}'
        pde_prepare_start = sync_time(device)
        activation_ranges = calibrate_pde_qat_activation_ranges(
            fp_model, physics, device,
            batches=args.pde_qat_calib_batches,
            batch=args.batch,
            quantize_first_last=(layer_quant_policy['pde_qat'][0] and layer_quant_policy['pde_qat'][1]),
        )
        q_pde = PDEQATMLP(
            fp_model,
            weight_bits=pde_w_bits,
            activation_bits=pde_a_bits,
            activation_ranges=activation_ranges,
            quantize_first=layer_quant_policy['pde_qat'][0],
            quantize_last=layer_quant_policy['pde_qat'][1],
        ).to(device)
        pde_steps = int(args.calib_steps if args.pde_qat_steps is None else args.pde_qat_steps)
        if os.path.exists(args.pde_qat_checkpoint) and not args.force_pde_qat_train and not args.force_train:
            q_pde.load_state_dict(torch.load(args.pde_qat_checkpoint, map_location=device))
            print(f'Loaded PDE-QAT checkpoint: {args.pde_qat_checkpoint}')
            add_timing(timings, pde_qat_name, 'qat_checkpoint_load_time_sec', elapsed_since(pde_prepare_start, device))
        else:
            train_pde_qat_burgers(
                q_pde, physics, device,
                steps=pde_steps,
                batch=args.batch,
                lr=args.pde_qat_lr,
                pde_w=args.fp32_pde_w,
                bc_w=args.fp32_bc_w,
                range_reg=args.pde_qat_range_reg,
            )
            safe_mkdir_for_file(args.pde_qat_checkpoint)
            torch.save(q_pde.state_dict(), args.pde_qat_checkpoint)
            print(f'Saved PDE-QAT checkpoint: {args.pde_qat_checkpoint}')
            add_timing(timings, pde_qat_name, 'qat_training_time_sec', elapsed_since(pde_prepare_start, device))
        q_pde.eval()
        add_timing(timings, pde_qat_name, 'method_preparation_time_sec',
                   timings[pde_qat_name].get('qat_training_time_sec', timings[pde_qat_name].get('qat_checkpoint_load_time_sec', 0.0)))
        evaluate_and_record(pde_qat_name, q_pde, {
            'pde_qat_weight_bits': float(pde_w_bits),
            'pde_qat_activation_bits': float(pde_a_bits),
            'pde_qat_first_layer_quantized': float(layer_quant_policy['pde_qat'][0]),
            'pde_qat_last_layer_quantized': float(layer_quant_policy['pde_qat'][1]),
        })

    if 'awq_pde' in requested_methods:
        awq_name = f'AWQ-PDE-W{args.awq_bits}G{args.awq_group_size}'
        awq_prepare_start = sync_time(device)
        q_awq = AWQPDEMLP(
            fp_model,
            bits=args.awq_bits,
            group_size=args.awq_group_size,
            quantize_first=layer_quant_policy['awq_pde'][0],
            quantize_last=layer_quant_policy['awq_pde'][1],
        ).to(device)
        awq_extra: Dict[str, float] = {}
        if os.path.exists(args.awq_pde_checkpoint) and not args.force_awq_pde and not args.force_train:
            q_awq.load_state_dict(torch.load(args.awq_pde_checkpoint, map_location=device))
            print(f'Loaded AWQ-PDE checkpoint: {args.awq_pde_checkpoint}')
            add_timing(timings, awq_name, 'ptq_checkpoint_load_time_sec', elapsed_since(awq_prepare_start, device))
        else:
            q_awq, awq_extra = build_awq_pde_model(
                fp_model,
                physics,
                device,
                AWQPDEConfig(
                    bits=args.awq_bits,
                    group_size=args.awq_group_size,
                    calib_batches=args.awq_calib_batches,
                    calib_batch=args.awq_calib_batch,
                    search_grid=args.awq_search_grid,
                    clip_grid=args.awq_clip_grid,
                    clip_min=args.awq_clip_min,
                    mse_w=args.awq_mse_w,
                    pde_w=args.awq_pde_w,
                    boundary_w=args.awq_boundary_w,
                    quantize_first=layer_quant_policy['awq_pde'][0],
                    quantize_last=layer_quant_policy['awq_pde'][1],
                ),
            )
            safe_mkdir_for_file(args.awq_pde_checkpoint)
            torch.save(q_awq.state_dict(), args.awq_pde_checkpoint)
            print(f'Saved AWQ-PDE checkpoint: {args.awq_pde_checkpoint}')
            add_timing(timings, awq_name, 'ptq_setup_time_sec', elapsed_since(awq_prepare_start, device))
        q_awq.eval()
        add_timing(
            timings,
            awq_name,
            'method_preparation_time_sec',
            timings[awq_name].get('ptq_setup_time_sec', timings[awq_name].get('ptq_checkpoint_load_time_sec', 0.0)),
        )
        awq_extra.update({
            'awq_weight_bits': float(args.awq_bits),
            'awq_group_size': float(args.awq_group_size),
            'awq_first_layer_quantized': float(layer_quant_policy['awq_pde'][0]),
            'awq_last_layer_quantized': float(layer_quant_policy['awq_pde'][1]),
        })
        evaluate_and_record(awq_name, q_awq, awq_extra)

    if 'woqq' in requested_methods:
        woqq_prepare_start = sync_time(device)
        woqq_config = WOQQConfig(
            bit_choices=bit_choices,
            target_avg_bits=float(args.target_avg_bits),
            alpha_grid=alpha_grid,
            hutchinson_samples=int(args.woqq_hutchinson_samples),
            lowrank_rank=int(args.woqq_lowrank_rank),
            n_points=int(args.woqq_n_points),
            n_boundary=int(args.woqq_n_boundary),
            fourier_modes=int(args.woqq_fourier_modes),
            temporal_modes=int(args.woqq_temporal_modes),
            local_probes=int(args.woqq_local_probes),
            local_sigma_x=float(args.woqq_local_sigma_x),
            local_sigma_t=float(args.woqq_local_sigma_t),
            sensitivity_lambda=float(args.woqq_sensitivity_lambda),
            direction_lambda=float(args.woqq_direction_lambda),
            lambda_out=float(args.woqq_lambda_out),
            lambda_weak=float(args.woqq_lambda_weak),
            lambda_clip=float(args.woqq_lambda_clip),
            calib_steps=int(args.woqq_calib_steps),
            calib_lr=float(args.woqq_calib_lr),
            calib_batch=int(args.woqq_calib_batch),
            normalize_observables=bool(args.woqq_normalize_observables),
            normalize_calibration_losses=bool(args.woqq_normalize_calibration_losses),
            include_global=bool(args.woqq_include_global),
            include_lowfreq=bool(args.woqq_include_lowfreq),
            include_local=bool(args.woqq_include_local),
            include_boundary=bool(args.woqq_include_boundary),
            quantize_first=layer_quant_policy['woqq'][0],
            quantize_last=layer_quant_policy['woqq'][1],
        )
        q_woqq, woqq_extra = build_woqq_model(fp_model, physics, device, woqq_config)
        woqq_name = f'WOQQ-PTQ+WeakCalib-avg{q_woqq.avg_bits():.2f}bit'
        add_timing(timings, woqq_name, 'ptq_setup_time_sec', float(woqq_extra.get('woqq_setup_time_sec', 0.0)))
        add_timing(timings, woqq_name, 'calibration_time_sec', float(woqq_extra.get('woqq_calibration_time_sec', 0.0)))
        add_timing(timings, woqq_name, 'method_preparation_time_sec', elapsed_since(woqq_prepare_start, device))
        evaluate_and_record(woqq_name, q_woqq, woqq_extra)

    if 'vnq' in requested_methods:
        vnq_prepare_start = sync_time(device)
        vnq_config = VNQConfig(
            bit_choices=bit_choices,
            target_avg_bits=float(args.target_avg_bits),
            alpha_grid=alpha_grid,
            hutchinson_samples=int(args.vnq_hutchinson_samples),
            lowrank_rank=int(args.vnq_lowrank_rank),
            n_points=int(args.vnq_n_points),
            n_boundary=int(args.vnq_n_boundary),
            ridge=float(args.vnq_ridge),
            max_spatial_order_extra=int(args.vnq_max_spatial_order_extra),
            max_poly_degree=int(args.vnq_max_poly_degree),
            stability_profile=str(args.vnq_stability_profile),
            wave_modes=int(args.vnq_wave_modes),
            stability_tol=float(args.vnq_stability_tol),
            neutral_tol=float(args.vnq_neutral_tol),
            coefficient_tol=float(args.vnq_coefficient_tol),
            coefficient_bound=float(args.vnq_coefficient_bound),
            max_subset_candidates=int(args.vnq_max_subset_candidates),
            allowed_w=float(args.vnq_allowed_w),
            stable_w=float(args.vnq_stable_w),
            neutral_w=float(args.vnq_neutral_w),
            unstable_w=float(args.vnq_unstable_w),
            perp_w=float(args.vnq_perp_w),
            boundary_w=float(args.vnq_boundary_w),
            sensitivity_lambda=float(args.vnq_sensitivity_lambda),
            direction_lambda=float(args.vnq_direction_lambda),
            lambda_out=float(args.vnq_lambda_out),
            lambda_signature=float(args.vnq_lambda_signature),
            lambda_clip=float(args.vnq_lambda_clip),
            calib_steps=int(args.vnq_calib_steps),
            calib_lr=float(args.vnq_calib_lr),
            calib_batch=int(args.vnq_calib_batch),
            normalize_signature=bool(args.vnq_normalize_signature),
            normalize_calibration_losses=bool(args.vnq_normalize_calibration_losses),
            include_boundary=bool(args.vnq_include_boundary),
            quantize_first=layer_quant_policy['vnq'][0],
            quantize_last=layer_quant_policy['vnq'][1],
            alternating_rounds=int(args.vnq_alternating_rounds),
            alternating_until_converged=bool(args.vnq_alternating_until_converged),
            alternating_alpha_tol=float(args.vnq_alternating_alpha_tol),
        )
        if bool(args.vnq_alternating):
            q_vnq, vnq_extra = build_alternating_vnq_model(fp_model, physics, device, vnq_config)
            vnq_name = f'Alter-VNQ-PTQ+StabilityCalib-avg{q_vnq.avg_bits():.2f}bit'
        else:
            q_vnq, vnq_extra = build_vnq_model(fp_model, physics, device, vnq_config)
            vnq_name = f'VNQ-PTQ+StabilityCalib-avg{q_vnq.avg_bits():.2f}bit'
        add_timing(timings, vnq_name, 'ptq_setup_time_sec', float(vnq_extra.get('vnq_setup_time_sec', 0.0)))
        add_timing(timings, vnq_name, 'calibration_time_sec', float(vnq_extra.get('vnq_calibration_time_sec', 0.0)))
        add_timing(timings, vnq_name, 'method_preparation_time_sec', elapsed_since(vnq_prepare_start, device))
        evaluate_and_record(vnq_name, q_vnq, vnq_extra)

    if 'output' in requested_methods:
        output_start = sync_time(device)
        q_output = make_uniform_channel_quant_model(fp_model, args.uniform_bits, device,
                                                   quantize_first=layer_quant_policy['output'][0],
                                                   quantize_last=layer_quant_policy['output'][1])
        calibrate_quant_ranges('output', fp_model, q_output, physics, device, args.calib_steps, args.batch, args.calib_lr,
                               CalibrationWeights(distill=1.0, clip_reg=1e-5))
        output_name = f'OutputCalib-{args.uniform_bits}bit'
        add_timing(timings, output_name, 'calibration_time_sec', elapsed_since(output_start, device))
        add_timing(timings, output_name, 'method_preparation_time_sec', timings[output_name]['calibration_time_sec'])
        evaluate_and_record(output_name, q_output)

    if 'cpn' in requested_methods:
        q_cpn = ChannelQuantMLP(fp_model, cpn_bits_by_layer, cpn_alpha_by_layer,
                                quantize_first=layer_quant_policy['cpn'][0],
                                quantize_last=layer_quant_policy['cpn'][1]).to(device)
        q_cpn.set_quant_trainable(False)
        q_cpn.eval()
        cpn_name = f'CPN-PTQ-avg{q_cpn.avg_bits():.2f}bit'
        add_timing(timings, cpn_name, 'ptq_setup_time_sec', cpn_setup_time_sec)
        add_timing(timings, cpn_name, 'method_preparation_time_sec', cpn_setup_time_sec)
        evaluate_and_record(cpn_name, q_cpn)

    if 'cpn_output' in requested_methods:
        q_cpn_calib = ChannelQuantMLP(fp_model, cpn_bits_by_layer, cpn_alpha_by_layer,
                                      quantize_first=layer_quant_policy['cpn'][0],
                                      quantize_last=layer_quant_policy['cpn'][1]).to(device)
        calib_start = sync_time(device)
        calibrate_quant_ranges('output', fp_model, q_cpn_calib, physics, device, args.calib_steps, args.batch, args.calib_lr,
                               CalibrationWeights(distill=1.0, clip_reg=1e-5))
        calib_time = elapsed_since(calib_start, device)
        cpn_calib_name = f'CPN-PTQ+OutputCalib-avg{q_cpn_calib.avg_bits():.2f}bit'
        add_timing(timings, cpn_calib_name, 'ptq_setup_time_sec', cpn_setup_time_sec)
        add_timing(timings, cpn_calib_name, 'calibration_time_sec', calib_time)
        add_timing(timings, cpn_calib_name, 'method_preparation_time_sec', cpn_setup_time_sec + calib_time)
        evaluate_and_record(cpn_calib_name, q_cpn_calib)

    if mlp_pcjc_v2_result is not None:
        for method_key in ('pcjc', 'pcjc_output', 'pcjc_boundary', 'pcjc_boundary_output'):
            if method_key not in requested_methods:
                continue
            model = mlp_pcjc_v2_result.models[method_key]
            method_name = mlp_pcjc_v2_result.labels[method_key]
            preparation_time = mlp_pcjc_v2_result.preparation_time_sec[method_key]
            add_timing(timings, method_name, 'ptq_setup_time_sec', preparation_time)
            add_timing(timings, method_name, 'method_preparation_time_sec', preparation_time)
            evaluate_and_record(method_name, model, {
                'mlp_pcjc_v2': 1.0,
                'adaptive_pcjc_v2': 1.0,
                'effective_avg_weight_bits': float(model.avg_bits()),
                'hard_rounding': float(model.is_hardened),
                'teacher_unchanged': float(mlp_pcjc_v2_result.diagnostics['teacher_unchanged']),
                'ptq_parameter_boundary_ok': float(
                    mlp_pcjc_v2_result.diagnostics['ptq_parameter_boundary_ok']
                ),
            })

    if pcjc_variant_resolved == 'legacy' and 'pcjc' in requested_methods:
        q_pcjc = ChannelQuantMLP(fp_model, pcjc_bits_by_layer, pcjc_alpha_by_layer,
                                 quantize_first=layer_quant_policy['pcjc'][0],
                                 quantize_last=layer_quant_policy['pcjc'][1]).to(device)
        q_pcjc.set_quant_trainable(False)
        q_pcjc.eval()
        pcjc_name = f'PCJC-PTQ-avg{q_pcjc.avg_bits():.2f}bit'
        add_timing(timings, pcjc_name, 'ptq_setup_time_sec', pcjc_setup_time_sec)
        add_timing(timings, pcjc_name, 'method_preparation_time_sec', pcjc_setup_time_sec)
        evaluate_and_record(pcjc_name, q_pcjc)

    if pcjc_variant_resolved == 'legacy' and 'pcjc_output' in requested_methods:
        q_pcjc_output = ChannelQuantMLP(fp_model, pcjc_bits_by_layer, pcjc_alpha_by_layer,
                                        quantize_first=layer_quant_policy['pcjc'][0],
                                        quantize_last=layer_quant_policy['pcjc'][1]).to(device)
        calib_start = sync_time(device)
        pcjc_calib_mode = str(args.pcjc_calib_mode)
        pcjc_calib_weights = (
            pcjc_calibration_weights_from_args(args)
            if pcjc_calib_mode == 'structure'
            else CalibrationWeights(
                distill=float(args.pcjc_calib_distill_w),
                clip_reg=float(args.pcjc_calib_clip_w),
                normalize=bool(args.pcjc_calib_normalize),
            )
        )
        calibrate_quant_ranges(
            pcjc_calib_mode,
            fp_model,
            q_pcjc_output,
            physics,
            device,
            args.calib_steps,
            args.batch,
            args.calib_lr,
            pcjc_calib_weights,
            generator=pcjc_generator if pcjc_calib_mode == 'structure' else None,
            pcjc_weights=pcjc_weights if pcjc_calib_mode == 'structure' else None,
        )
        calib_time = elapsed_since(calib_start, device)
        pcjc_output_label = 'StructCalib' if pcjc_calib_mode == 'structure' else 'OutputCalib'
        pcjc_output_name = f'PCJC+{pcjc_output_label}-avg{q_pcjc_output.avg_bits():.2f}bit'
        add_timing(timings, pcjc_output_name, 'ptq_setup_time_sec', pcjc_setup_time_sec)
        add_timing(timings, pcjc_output_name, 'calibration_time_sec', calib_time)
        add_timing(timings, pcjc_output_name, 'method_preparation_time_sec', pcjc_setup_time_sec + calib_time)
        evaluate_and_record(pcjc_output_name, q_pcjc_output)

    if pcjc_variant_resolved == 'legacy' and 'pcjc_boundary' in requested_methods:
        q_pcjc_bc = ChannelQuantMLP(fp_model, pcjc_bc_bits_by_layer, pcjc_bc_alpha_by_layer,
                                    quantize_first=layer_quant_policy['pcjc'][0],
                                    quantize_last=layer_quant_policy['pcjc'][1]).to(device)
        q_pcjc_bc.set_quant_trainable(False)
        q_pcjc_bc.eval()
        pcjc_bc_name = f'PCJC+Boundary-avg{q_pcjc_bc.avg_bits():.2f}bit'
        add_timing(timings, pcjc_bc_name, 'ptq_setup_time_sec', pcjc_boundary_setup_time_sec)
        add_timing(timings, pcjc_bc_name, 'method_preparation_time_sec', pcjc_boundary_setup_time_sec)
        evaluate_and_record(pcjc_bc_name, q_pcjc_bc)

    if pcjc_variant_resolved == 'legacy' and 'pcjc_boundary_output' in requested_methods:
        q_pcjc_bc_output = ChannelQuantMLP(fp_model, pcjc_bc_bits_by_layer, pcjc_bc_alpha_by_layer,
                                           quantize_first=layer_quant_policy['pcjc'][0],
                                           quantize_last=layer_quant_policy['pcjc'][1]).to(device)
        calib_start = sync_time(device)
        pcjc_calib_mode = str(args.pcjc_calib_mode)
        pcjc_calib_weights = (
            pcjc_calibration_weights_from_args(args)
            if pcjc_calib_mode == 'structure'
            else CalibrationWeights(
                distill=float(args.pcjc_calib_distill_w),
                clip_reg=float(args.pcjc_calib_clip_w),
                normalize=bool(args.pcjc_calib_normalize),
            )
        )
        calibrate_quant_ranges(
            pcjc_calib_mode,
            fp_model,
            q_pcjc_bc_output,
            physics,
            device,
            args.calib_steps,
            args.batch,
            args.calib_lr,
            pcjc_calib_weights,
            generator=pcjc_generator if pcjc_calib_mode == 'structure' else None,
            pcjc_weights=pcjc_boundary_weights if pcjc_calib_mode == 'structure' else None,
        )
        calib_time = elapsed_since(calib_start, device)
        pcjc_output_label = 'StructCalib' if pcjc_calib_mode == 'structure' else 'OutputCalib'
        pcjc_bc_output_name = f'PCJC+{pcjc_output_label}+Boundary-avg{q_pcjc_bc_output.avg_bits():.2f}bit'
        add_timing(timings, pcjc_bc_output_name, 'ptq_setup_time_sec', pcjc_boundary_setup_time_sec)
        add_timing(timings, pcjc_bc_output_name, 'calibration_time_sec', calib_time)
        add_timing(timings, pcjc_bc_output_name, 'method_preparation_time_sec', pcjc_boundary_setup_time_sec + calib_time)
        evaluate_and_record(pcjc_bc_output_name, q_pcjc_bc_output)

    if 'psc' in requested_methods:
        psc_start = sync_time(device)
        q_psc = make_uniform_channel_quant_model(fp_model, args.uniform_bits, device,
                                                quantize_first=layer_quant_policy['psc'][0],
                                                quantize_last=layer_quant_policy['psc'][1])
        calibrate_quant_ranges('psc', fp_model, q_psc, physics, device, args.calib_steps, args.batch, args.calib_lr,
                               CalibrationWeights(distill=1.0, pde_abs=0.1, pde_match=0.2, derivative=0.03,
                                                  boundary=0.2, mass=0.2, spectrum=0.1, clip_reg=1e-5))
        psc_name = f'PSC-LossCalib-{args.uniform_bits}bit'
        add_timing(timings, psc_name, 'calibration_time_sec', elapsed_since(psc_start, device))
        add_timing(timings, psc_name, 'method_preparation_time_sec', timings[psc_name]['calibration_time_sec'])
        evaluate_and_record(psc_name, q_psc)

    print_metrics_table(metrics)

    results = {
        'args': vars(args),
        'equation': physics.name,
        'physics': asdict(physics.cfg),
        'model_arch': args.model_arch,
        'pcjc_variant_requested': args.pcjc_variant,
        'pcjc_variant_resolved': pcjc_variant_resolved,
        'mlp_pcjc_v2': None if mlp_pcjc_v2_result is None else mlp_pcjc_v2_result.diagnostics,
        'adaptive_pcjc_v2': None if mlp_pcjc_v2_result is None else mlp_pcjc_v2_result.diagnostics,
        'model_config': {
            'width': args.width,
            'depth': args.depth,
            'fourier_features': args.fourier_features,
            'fourier_sigma': args.fourier_sigma,
            'siren_omega0': args.siren_omega0,
            'pirate_alpha_init': args.pirate_alpha_init,
        },
        'structure_cfg': asdict(structure_cfg),
        'pcjc_cfg': asdict(pcjc_cfg),
        'pcjc_weight_profile': pcjc_weight_profile,
        'pcjc_sampling_profile': getattr(physics, 'pcjc_sampling_profile', 'random'),
        'pcjc_weights': asdict(pcjc_weights),
        'pcjc_boundary_weights': asdict(pcjc_boundary_weights),
        'pcjc_eval_weights': asdict(pcjc_eval_weights),
        'pcjc_calib_config': {
            'pcjc_first_layer_min_bits': args.pcjc_first_layer_min_bits,
            'pcjc_last_layer_min_bits': args.pcjc_last_layer_min_bits,
            'pcjc_calib_mode': args.pcjc_calib_mode,
            'pcjc_calib_distill_w': args.pcjc_calib_distill_w,
            'pcjc_calib_pde_w': args.pcjc_calib_pde_w,
            'pcjc_calib_pde_match_w': args.pcjc_calib_pde_match_w,
            'pcjc_calib_boundary_w': args.pcjc_calib_boundary_w,
            'pcjc_calib_pcjc_w': args.pcjc_calib_pcjc_w,
            'pcjc_calib_clip_w': args.pcjc_calib_clip_w,
            'pcjc_calib_normalize': args.pcjc_calib_normalize,
        },
        'pcjc_allowed_names': pcjc_info['A_names'],
        'pcjc_candidate_names': pcjc_info['C_names'],
        'pcjc_filter_report': pcjc_info['filter_report'],
        'layer_names': layer_names,
        'selected_methods': sorted(requested_methods),
        'cpn_channel_sensitivity': None if cpn_channel_sens is None else tensor_list_to_python(cpn_channel_sens),
        'cpn_direction_info_summary': None if cpn_direction_infos is None else direction_info_to_jsonable(cpn_direction_infos),
        'cpn_allocation': cpn_alloc,
        'pcjc_channel_sensitivity': None if pcjc_channel_sens is None else tensor_list_to_python(pcjc_channel_sens),
        'pcjc_direction_info_summary': None if pcjc_direction_infos is None else direction_info_to_jsonable(pcjc_direction_infos),
        'pcjc_allocation': pcjc_alloc,
        'pcjc_boundary_channel_sensitivity': None if pcjc_bc_channel_sens is None else tensor_list_to_python(pcjc_bc_channel_sens),
        'pcjc_boundary_direction_info_summary': None if pcjc_bc_direction_infos is None else direction_info_to_jsonable(pcjc_bc_direction_infos),
        'pcjc_boundary_allocation': pcjc_bc_alloc,
        'alpha_grid': alpha_grid,
        'timings': timings,
        'pde_qat_config': {
            'pde_qat_bits': args.pde_qat_bits,
            'pde_qat_weight_bits': args.pde_qat_weight_bits,
            'pde_qat_activation_bits': args.pde_qat_activation_bits,
            'pde_qat_steps': args.pde_qat_steps,
            'pde_qat_lr': args.pde_qat_lr,
            'pde_qat_calib_batches': args.pde_qat_calib_batches,
            'pde_qat_range_reg': args.pde_qat_range_reg,
            'pde_qat_quantize_first_last_legacy': args.pde_qat_quantize_first_last,
            'pde_qat_quantize_first_layer': layer_quant_policy['pde_qat'][0],
            'pde_qat_quantize_last_layer': layer_quant_policy['pde_qat'][1],
        },
        'awq_pde_config': {
            'awq_bits': args.awq_bits,
            'awq_group_size': args.awq_group_size,
            'awq_calib_batches': args.awq_calib_batches,
            'awq_calib_batch': args.awq_calib_batch,
            'awq_search_grid': args.awq_search_grid,
            'awq_clip_grid': args.awq_clip_grid,
            'awq_clip_min': args.awq_clip_min,
            'awq_mse_w': args.awq_mse_w,
            'awq_pde_w': args.awq_pde_w,
            'awq_boundary_w': args.awq_boundary_w,
            'awq_quantize_first_layer': layer_quant_policy['awq_pde'][0],
            'awq_quantize_last_layer': layer_quant_policy['awq_pde'][1],
        },
        'woqq_config': {
            'woqq_n_points': args.woqq_n_points,
            'woqq_n_boundary': args.woqq_n_boundary,
            'woqq_fourier_modes': args.woqq_fourier_modes,
            'woqq_temporal_modes': args.woqq_temporal_modes,
            'woqq_local_probes': args.woqq_local_probes,
            'woqq_local_sigma_x': args.woqq_local_sigma_x,
            'woqq_local_sigma_t': args.woqq_local_sigma_t,
            'woqq_hutchinson_samples': args.woqq_hutchinson_samples,
            'woqq_lowrank_rank': args.woqq_lowrank_rank,
            'woqq_sensitivity_lambda': args.woqq_sensitivity_lambda,
            'woqq_direction_lambda': args.woqq_direction_lambda,
            'woqq_lambda_out': args.woqq_lambda_out,
            'woqq_lambda_weak': args.woqq_lambda_weak,
            'woqq_lambda_clip': args.woqq_lambda_clip,
            'woqq_calib_steps': args.woqq_calib_steps,
            'woqq_calib_lr': args.woqq_calib_lr,
            'woqq_calib_batch': args.woqq_calib_batch,
            'woqq_include_global': args.woqq_include_global,
            'woqq_include_lowfreq': args.woqq_include_lowfreq,
            'woqq_include_local': args.woqq_include_local,
            'woqq_include_boundary': args.woqq_include_boundary,
            'woqq_normalize_observables': args.woqq_normalize_observables,
            'woqq_normalize_calibration_losses': args.woqq_normalize_calibration_losses,
            'woqq_quantize_first_layer': layer_quant_policy['woqq'][0],
            'woqq_quantize_last_layer': layer_quant_policy['woqq'][1],
        },
        'vnq_config': {
            'vnq_n_points': args.vnq_n_points,
            'vnq_n_boundary': args.vnq_n_boundary,
            'vnq_ridge': args.vnq_ridge,
            'vnq_max_spatial_order_extra': args.vnq_max_spatial_order_extra,
            'vnq_max_poly_degree': args.vnq_max_poly_degree,
            'vnq_stability_profile': args.vnq_stability_profile,
            'vnq_wave_modes': args.vnq_wave_modes,
            'vnq_stability_tol': args.vnq_stability_tol,
            'vnq_neutral_tol': args.vnq_neutral_tol,
            'vnq_coefficient_tol': args.vnq_coefficient_tol,
            'vnq_coefficient_bound': args.vnq_coefficient_bound,
            'vnq_max_subset_candidates': args.vnq_max_subset_candidates,
            'vnq_allowed_w': args.vnq_allowed_w,
            'vnq_stable_w': args.vnq_stable_w,
            'vnq_neutral_w': args.vnq_neutral_w,
            'vnq_unstable_w': args.vnq_unstable_w,
            'vnq_perp_w': args.vnq_perp_w,
            'vnq_boundary_w': args.vnq_boundary_w,
            'vnq_hutchinson_samples': args.vnq_hutchinson_samples,
            'vnq_lowrank_rank': args.vnq_lowrank_rank,
            'vnq_sensitivity_lambda': args.vnq_sensitivity_lambda,
            'vnq_direction_lambda': args.vnq_direction_lambda,
            'vnq_lambda_out': args.vnq_lambda_out,
            'vnq_lambda_signature': args.vnq_lambda_signature,
            'vnq_lambda_clip': args.vnq_lambda_clip,
            'vnq_calib_steps': args.vnq_calib_steps,
            'vnq_calib_lr': args.vnq_calib_lr,
            'vnq_calib_batch': args.vnq_calib_batch,
            'vnq_alternating': args.vnq_alternating,
            'vnq_alternating_rounds': args.vnq_alternating_rounds,
            'vnq_alternating_until_converged': args.vnq_alternating_until_converged,
            'vnq_alternating_alpha_tol': args.vnq_alternating_alpha_tol,
            'vnq_include_boundary': args.vnq_include_boundary,
            'vnq_normalize_signature': args.vnq_normalize_signature,
            'vnq_normalize_calibration_losses': args.vnq_normalize_calibration_losses,
            'vnq_quantize_first_layer': layer_quant_policy['vnq'][0],
            'vnq_quantize_last_layer': layer_quant_policy['vnq'][1],
        },
        'layer_quant_policy': {k: {'quantize_first': v[0], 'quantize_last': v[1]} for k, v in layer_quant_policy.items()},
        'timing_config': {
            'timing_batch': args.timing_batch,
            'timing_warmup': args.timing_warmup,
            'timing_repeats': args.timing_repeats,
        },
        'metrics': metrics,
    }
    safe_mkdir_for_file(args.output_json)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f'\nSaved results to: {args.output_json}')
    return results
