"""Optuna hyperparameter search for DiffDeuR on the validation patients (never the test set).

The first trial is always the current DIFFDEUR_SETTINGS, so the search can only report an improvement over it.
Every trial runs on the same val slices with the same LF noise and seeds, so trials are directly comparable.
The study lives in an SQLite file: stop at any time and rerun the same command to continue, or start a second
process with the same command to search in parallel on the same GPU.

Examples:
    pip install optuna
    python tune.py --n_trials 60                          # maximise PSNR (default)
    python tune.py --objective psnr_ssim --study psnr_ssim
    python tune.py --objective multi --study pareto        # PSNR up, LPIPS down -> Pareto front (no pruning)
    python tune.py --report                                # best trials + parameter importance, runs nothing
"""
import os
import math
import time
import argparse
import statistics
import torch
import optuna

import main_diffdeur as m
from diffdeur_inr import INR_MLP
from evaluate import load_lpips


def search_space(trial):
    """Returns (num_freqs, num_steps, run_diffdeur settings) for one trial."""
    num_freqs = trial.suggest_int("num_freqs", 5, 9)
    num_steps = trial.suggest_int("num_steps", 300, 1500, step=100)
    settings = dict(
        mc_weighting="diffpir",
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        lambda_base=trial.suggest_float("lambda_base", 1.0, 20.0, log=True),
        lambda_max=trial.suggest_float("lambda_max", 10.0, 200.0, log=True),
        sigma_start=trial.suggest_float("sigma_start", 0.03, 0.5, log=True),
        inr_inner_iters=trial.suggest_int("inr_inner_iters", 3, 20, log=True),
        xi=trial.suggest_float("xi", 0.0, 1.0),
        mu=trial.suggest_float("mu", 0.0, 1.0),
        warmup_iters=trial.suggest_int("warmup_iters", 100, 600, step=100),
    )
    return num_freqs, num_steps, settings


def baseline_params():
    """Current DIFFDEUR_SETTINGS in search-space form (enqueued as trial 0)."""
    s = m.DIFFDEUR_SETTINGS
    return dict(num_freqs=m.INR_NUM_FREQS, num_steps=m.NUM_STEPS, lr=s["lr"], lambda_base=s["lambda_base"],
                lambda_max=s["lambda_max"], sigma_start=s["sigma_start"], inr_inner_iters=s["inr_inner_iters"],
                xi=s["xi"], mu=s["mu"], warmup_iters=s["warmup_iters"])


def make_sigmas(num_steps, sigma_max, device):
    return torch.exp(torch.linspace(math.log(m.SAMPLING_SIGMA_MIN), math.log(sigma_max), num_steps)).to(device)


def report(study, multi):
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    print(f"Study '{study.study_name}': {len(done)} complete / {len(study.trials)} trials")
    if not done:
        return
    base = study.trials[0]
    if base.state == optuna.trial.TrialState.COMPLETE:
        print(f"Baseline (trial 0): {base.user_attrs}")
    best = study.best_trials if multi else sorted(done, key=lambda t: t.value, reverse=True)[:5]
    print("\nPareto front:" if multi else "\nTop 5 trials:")
    for t in best:
        print(f"  #{t.number}: {t.user_attrs}\n      {t.params}")
    if not multi and len(done) >= 10:
        print("\nParameter importance (fANOVA):")
        for k, v in optuna.importance.get_param_importances(study).items():
            print(f"  {k:<16} {v:.3f}")
    t = best[0]
    p = t.params
    print("\nConfirm on more val slices (then, once, on test with --split test):")
    print(f"  python evaluate.py --methods lf,diffdeur --split val --num_slices 30 --tag val_trial{t.number} "
          f"--num_freqs {p['num_freqs']} --num_steps {p['num_steps']} --lr {p['lr']:.2e} "
          f"--lambda_base {p['lambda_base']:.3f} --lambda_max {p['lambda_max']:.1f} "
          f"--sigma_start {p['sigma_start']:.4f} --inr_inner_iters {p['inr_inner_iters']} --xi {p['xi']:.3f} "
          f"--mu {p['mu']:.3f} --warmup_iters {p['warmup_iters']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objective", default="psnr", choices=["psnr", "psnr_ssim", "multi"],
                        help="psnr | psnr_ssim (PSNR + 20*SSIM, ~equal weight) | multi (PSNR max, LPIPS min)")
    parser.add_argument("--study", default=None, help="study name (default: the objective name)")
    parser.add_argument("--n_trials", type=int, default=60, help="trials for THIS process")
    parser.add_argument("--timeout_hours", type=float, default=None)
    parser.add_argument("--num_slices", type=int, default=8, help="val slices per trial (~41 s each at baseline)")
    parser.add_argument("--report", action="store_true", help="print results of the study and exit")
    args = parser.parse_args()

    multi = args.objective == "multi"
    study_name = args.study or args.objective
    os.makedirs("local_results", exist_ok=True)
    storage = "sqlite:///local_results/optuna.db"
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True,
        directions=["maximize", "minimize"] if multi else ["maximize"],
        # No fixed seed: parallel processes on the same study must not propose the same trials
        sampler=optuna.samplers.TPESampler(multivariate=True),
        # Prune a trial whose running mean is below the median of earlier trials at the same slice
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=2),
    )
    if args.report:
        report(study, multi)
        raise SystemExit

    if not study.trials:
        study.enqueue_trial(baseline_params())

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    forward_op, score_net, dataset, sigmas = m.load_experiment(DEVICE, split="val")
    sigma_max = sigmas[-1].item()
    lpips_fn = load_lpips(DEVICE)
    if multi and lpips_fn is None:
        raise SystemExit("--objective multi needs LPIPS: pip install lpips")

    # Fixed LF realisations (dataset[idx] draws new noise on every call)
    indices = m.test_slice_indices(dataset, args.num_slices)
    slices = []
    for n, idx in enumerate(indices):
        torch.manual_seed(n)
        lf, hf = dataset[idx]
        slices.append((lf.unsqueeze(0).to(DEVICE), hf.unsqueeze(0).to(DEVICE)))
    print(f"Running on {DEVICE} | study '{study_name}' ({args.objective}) | {len(slices)} val slices: "
          f"{[dataset.files[i] for i in indices]}")

    def objective(trial):
        num_freqs, num_steps, settings = search_space(trial)
        trial_sigmas = make_sigmas(num_steps, sigma_max, DEVICE)
        psnrs, ssims, lpipss, t0 = [], [], [], time.time()
        for n, (lf, hf) in enumerate(slices):
            torch.manual_seed(1000 + n)
            out = m.run_diffdeur(lf, score_net, INR_MLP(num_freqs=num_freqs).to(DEVICE), forward_op, trial_sigmas,
                                 DEVICE, **settings)
            psnrs.append(m.psnr(out, hf))
            ssims.append(m.ssim(out, hf))
            if lpips_fn:
                lpipss.append(lpips_fn(out, hf))
            if not math.isfinite(psnrs[-1]):
                raise optuna.TrialPruned("non-finite PSNR")
            if not multi:
                value = statistics.mean(psnrs) + (20 * statistics.mean(ssims) if args.objective == "psnr_ssim" else 0)
                trial.report(value, n)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        attrs = dict(psnr=round(statistics.mean(psnrs), 3), ssim=round(statistics.mean(ssims), 4),
                     lpips=round(statistics.mean(lpipss), 4) if lpipss else None,
                     sec_per_slice=round((time.time() - t0) / len(slices), 1))
        for k, v in attrs.items():
            trial.set_user_attr(k, v)
        print(f"Trial {trial.number}: {attrs} | {trial.params}")
        if multi:
            return attrs["psnr"], attrs["lpips"]
        return attrs["psnr"] + (20 * attrs["ssim"] if args.objective == "psnr_ssim" else 0)

    study.optimize(objective, n_trials=args.n_trials,
                   timeout=args.timeout_hours * 3600 if args.timeout_hours else None)
    report(study, multi)
