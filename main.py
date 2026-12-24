"""Entry point for modular PCJC experiments."""

from pcjc_exp.config import parse_args


def main() -> None:
    args = parse_args()
    if getattr(args, 'model_backend', 'mlp') == 'poseidon_l':
        from pcjc_exp.poseidon_l import run_poseidon_l_experiment

        run_poseidon_l_experiment(args)
        return
    from pcjc_exp.experiment import run_experiment

    run_experiment(args)


if __name__ == '__main__':
    main()
