#!/usr/bin/env python3
"""Generate experiment queue JSONL for the LDM4TS scheduler.

Emits P0.1 (full model, ETTh1+Weather, 4 horizons) and P1.1 (main tables, 3 seeds,
all 6 datasets, 4 horizons) that need NO new code. VAE/TC controls (P0.3/P0.4) are
added later once their model variants are implemented.
"""
import json
import sys

# dataset: (data_flag, root_path, data_file, enc_in/c_out)
DATASETS = {
    "ETTh1": ("ETTh1", "./dataset/ETT-small/", "ETTh1.csv", 7),
    "ETTh2": ("ETTh2", "./dataset/ETT-small/", "ETTh2.csv", 7),
    "ETTm1": ("ETTm1", "./dataset/ETT-small/", "ETTm1.csv", 7),
    "ETTm2": ("ETTm2", "./dataset/ETT-small/", "ETTm2.csv", 7),
    "Weather": ("custom", "./dataset/weather/", "weather.csv", 21),
    "Exchange": ("custom", "./dataset/exchange_rate/", "exchange_rate.csv", 8),
    "ECL": ("custom", "./dataset/electricity/", "electricity.csv", 321),
    "Traffic": ("custom", "./dataset/traffic/", "traffic.csv", 862),
    "ILI": ("custom", "./dataset/illness/", "national_illness.csv", 7),
}

# ILI uses shorter horizons by convention
HORIZONS = {"ILI": [24, 36, 48, 60]}
DEFAULT_HORIZONS = [96, 192, 336, 720]
DEFAULT_SEQ = 96
ILI_SEQ = 36


# Dominant seasonal period per dataset (samples per natural cycle). Using seq_len as the
# "periodicity" degenerates the SEG view to a single column (no 2D periodic structure at all);
# these are the conventional values used by the time-series-as-image literature.
PERIODICITY = {
    "ETTh1": 24, "ETTh2": 24,          # hourly -> daily cycle (96/24 = 4 columns)
    "ETTm1": 24, "ETTm2": 24,          # 15-min: daily=96 equals seq_len, so use a 6h sub-cycle
    "Weather": 24,                      # 10-min: daily=144 > seq_len, use a 4h sub-cycle
    "ECL": 24, "Traffic": 24,          # hourly -> daily cycle
    "Exchange": 8, "ILI": 12,          # non-seasonal / weekly-ILI: keep >=4 columns
}


def base_args(name, pred_len, seq_len, seed, output_type="full", extra=None, tag=""):
    flag, root, dfile, cin = DATASETS[name]
    # model_id MUST be unique per variant, otherwise checkpoint paths collide (the setting
    # string in run_ldm.py is built from model_id + dims and drives ./checkpoints/<setting>/).
    mid = f"{name}_{seq_len}_{pred_len}_s{seed}_{output_type}"
    if tag:
        mid += f"_{tag}"
    args = [
        "--task_name", "long_term_forecast", "--is_training", "1",
        "--model_id", mid,
        "--model", "LDM4TS", "--data", flag,
        "--root_path", root, "--data_path", dfile, "--features", "M",
        "--seq_len", str(seq_len), "--label_len", str(seq_len // 2),
        "--pred_len", str(pred_len),
        "--enc_in", str(cin), "--dec_in", str(cin), "--c_out", str(cin),
        "--d_model", "128", "--d_ldm", "256", "--d_fusion", "256",
        "--e_layers", "2", "--n_heads", "2",
        "--train_epochs", "10", "--batch_size", "32", "--num_workers", "4",
        "--itr", "1", "--des", "IF", "--output_type", output_type,
        "--inference_steps", "20", "--seed", str(seed),
        "--periodicity", str(PERIODICITY.get(name, 24)),
    ]
    if extra:
        args += extra
    return args


def emit(f, exp_id, purpose, reviewers, seed, data_file, args):
    f.write(json.dumps({
        "exp_id": exp_id, "purpose": purpose, "reviewers": reviewers,
        "seed": seed, "data_file": data_file, "args": args,
    }) + "\n")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "p01"
    out = sys.argv[2] if len(sys.argv) > 2 else f"experiments_runner/queue_{which}.jsonl"

    with open(out, "w") as f:
        if which == "p01":
            # P0.1: full model sanity, ETTh1 + Weather, 4 horizons, seed 1
            for name in ["ETTh1", "Weather"]:
                seq = DEFAULT_SEQ
                for pl in DEFAULT_HORIZONS:
                    _, root, dfile, _ = DATASETS[name]
                    emit(f, f"p01_{name}_pl{pl}_s1",
                         "P0.1 full-path main run", "R1.6,R1.7,R7.2", 1,
                         root + dfile, base_args(name, pl, seq, 1))
        elif which == "p03":
            # P0.3 VAE control: 4 modes x {ETTh1, Weather} x pred_len 96, seed 1.
            for name in ["ETTh1", "Weather"]:
                _, root, dfile, _ = DATASETS[name]
                for vm in ["frozen", "trainable", "ts_ae", "direct"]:
                    args = base_args(name, 96, DEFAULT_SEQ, 1, extra=["--vae_mode", vm], tag=f"vae{vm}")
                    emit(f, f"p03_{name}_vae_{vm}_s1",
                         f"P0.3 VAE control vae_mode={vm}", "R1.2,R5.1,R7.5", 1,
                         root + dfile, args)
        elif which == "p04":
            # P0.4 TC control: 4 modes x {ETTh1, Weather} x pred_len 96, seed 1.
            for name in ["ETTh1", "Weather"]:
                _, root, dfile, _ = DATASETS[name]
                for tm in ["bert", "numeric_text", "numeric_mlp", "none"]:
                    args = base_args(name, 96, DEFAULT_SEQ, 1, extra=["--tc_mode", tm], tag=f"tc{tm}")
                    emit(f, f"p04_{name}_tc_{tm}_s1",
                         f"P0.4 TC control tc_mode={tm}", "R1.3,R4.8,R7.7", 1,
                         root + dfile, args)
        elif which == "p13":
            # P1.3 view selection (R1.1/R4.2/R4.7): single views and view-drop ablations on
            # ETTh1+Weather, pred 96/192, 2 seeds. Uses the output_type routing already fixed.
            for name in ["ETTh1", "Weather"]:
                _, root, dfile, _ = DATASETS[name]
                for ot in ["full", "without_seg", "without_gaf", "without_rp"]:
                    for seed in [1, 2]:
                        for pl in [96, 192]:
                            args = base_args(name, pl, DEFAULT_SEQ, seed, output_type=ot,
                                             tag=f"vw{ot}")
                            emit(f, f"p13_{name}_{ot}_pl{pl}_s{seed}",
                                 f"P1.3 view selection {ot}", "R1.1,R4.2,R4.7", seed,
                                 root + dfile, args)
        elif which == "p14":
            # P1.4 gate diagnostics + fusion-operator ablation (R1.5/R4.6/R3.5/R4.3).
            for name in ["ETTh1", "Weather"]:
                _, root, dfile, _ = DATASETS[name]
                for ot in ["full", "simple_add", "without_TE", "without_VE"]:
                    for pl in [96, 192]:
                        args = base_args(name, pl, DEFAULT_SEQ, 1, output_type=ot, tag=f"gt{ot}")
                        emit(f, f"p14_{name}_{ot}_pl{pl}_s1",
                             f"P1.4 gate/fusion {ot}", "R1.5,R4.6,R3.5,R4.3", 1,
                             root + dfile, args)
        elif which == "p19":
            # P1.9 input-length study (R4.5): lookback 96/192/336/512 on ETTh1+Weather.
            for name in ["ETTh1", "Weather"]:
                _, root, dfile, _ = DATASETS[name]
                for sl in [96, 192, 336, 512]:
                    args = base_args(name, 96, sl, 1, tag=f"sl{sl}")
                    emit(f, f"p19_{name}_sl{sl}_pl96_s1",
                         f"P1.9 lookback {sl}", "R4.5", 1, root + dfile, args)
        elif which == "p15b":
            # P1.5b (D5.1): learned quantile head + pinball loss, to obtain genuinely calibrated
            # intervals (the diffusion-sampling spread gave PICP@90 0.063). Same datasets as P1.5.
            for name in ["ETTh1", "ETTh2", "ETTm2"]:
                _, root, dfile, _ = DATASETS[name]
                for seed in [1, 2, 3]:
                    for pl in [96, 192]:
                        args = base_args(name, pl, DEFAULT_SEQ, seed, tag="qh",
                                         extra=["--use_quantile_head", "1",
                                                "--lambda_quantile", "1.0"])
                        emit(f, f"p15b_{name}_pl{pl}_s{seed}",
                             "P1.5b quantile-head calibrated intervals", "R3.2,R3.3,R7.11", seed,
                             root + dfile, args)
        elif which == "p16":
            # P1.6 baseline fairness rerun (R7.10/R5.2): identical split/horizon/budget/preprocessing
            # as our own runs. Recent SOTA + classic references, all already vendored in models/.
            BASELINES = ["iTransformer", "TimeMixer", "TimeXer", "VisionTS",
                         "PatchTST", "TimesNet", "DLinear"]
            for name in ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather"]:
                _, root, dfile, cin = DATASETS[name]
                # Model-specific required args (official defaults) so each baseline runs in its
                # intended configuration while sharing split/horizon/budget with our model.
                BL_EXTRA = {
                    "TimeMixer": ["--down_sampling_layers", "3", "--down_sampling_window", "2",
                                  "--down_sampling_method", "avg", "--channel_independence", "0"],
                }
                for bl in BASELINES:
                    for pl in DEFAULT_HORIZONS:
                        args = base_args(name, pl, DEFAULT_SEQ, 1, tag=f"bl{bl}",
                                         extra=BL_EXTRA.get(bl))
                        args[args.index("LDM4TS")] = bl
                        emit(f, f"p16_{name}_{bl}_pl{pl}_s1",
                             f"P1.6 baseline {bl} same-protocol", "R7.10,R5.2", 1,
                             root + dfile, args)
        elif which == "p12":
            # P1.2 few-shot (R7.8): regenerate few-shot tables at 5% and 10% on ETT+Weather+ECL.
            # cheap datasets first. 3 seeds. task_name=few_shot_forecast, --percent 0.05/0.10.
            fs_sets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "ECL"]
            for name in fs_sets:
                _, root, dfile, _ = DATASETS[name]
                for pct in [0.10, 0.05]:
                    for seed in [1, 2, 3]:
                        for pl in DEFAULT_HORIZONS:
                            args = base_args(name, pl, DEFAULT_SEQ, seed,
                                             tag=f"fs{int(pct*100)}",
                                             extra=["--percent", str(pct)])
                            # switch task
                            args[args.index("long_term_forecast")] = "few_shot_forecast"
                            emit(f, f"p12_{name}_pl{pl}_p{int(pct*100)}_s{seed}",
                                 "P1.2 few-shot regenerate", "R7.8,C8", seed,
                                 root + dfile, args)
        elif which == "p15":
            # P1.5 probabilistic (R3.2/R7.11): CRPS/QICE/coverage/reliability/NLL on 3 ETT sets,
            # 3 seeds, pred_len 96/192. Uses LDM4TS_prob + task probabilistic_forecast.
            for name in ["ETTh1", "ETTh2", "ETTm2"]:
                _, root, dfile, _ = DATASETS[name]
                for seed in [1, 2, 3]:
                    for pl in [96, 192]:
                        args = base_args(name, pl, DEFAULT_SEQ, seed, tag="prob",
                                         extra=["--num_samples", "100"])
                        args[args.index("long_term_forecast")] = "probabilistic_forecast"
                        args[args.index("LDM4TS")] = "LDM4TS_prob"
                        emit(f, f"p15_{name}_pl{pl}_s{seed}",
                             "P1.5 probabilistic", "R3.2,R3.3,R7.11", seed,
                             root + dfile, args)
        elif which in ("p11s", "p11s_ett", "p11s_rest"):
            # P1.1-S: the REAL multi-seed main table (audit A1 / OPTIMIZATION_LOG O6).
            # `--seed` now actually seeds initialisation and shuffling, so these 3 runs per cell
            # are genuine seed replicates, unlike p11. Also carries the O1 per-dataset
            # periodicity, so p11s is internally one single configuration (fixes A2 for itself).
            # exp_id prefix p11s and tag "ms" keep both the run dirs and the checkpoint paths
            # disjoint from every existing run (see checkpoint-collision note in base_args).
            ett = ["ETTh1", "ETTh2", "Exchange", "ILI"]
            rest = ["ETTm1", "ETTm2", "Weather", "ECL", "Traffic"]
            order = {"p11s": ett + rest, "p11s_ett": ett, "p11s_rest": rest}[which]
            for name in order:
                seq = ILI_SEQ if name == "ILI" else DEFAULT_SEQ
                horizons = HORIZONS.get(name, DEFAULT_HORIZONS)
                _, root, dfile, _ = DATASETS[name]
                for pl in horizons:
                    # seed is the INNER loop so each (dataset, horizon) cell completes all three
                    # seeds before the next horizon starts: partial results stay usable.
                    for seed in [1, 2, 3]:
                        a = base_args(name, pl, seq, seed, tag="ms")
                        # 1 loader worker: with several packed jobs the default 4 workers x
                        # torch's intra-op pool thrashed the CPU and made jobs ~8x slower.
                        a[a.index("--num_workers") + 1] = "1"
                        emit(f, f"p11s_{name}_pl{pl}_s{seed}",
                             "P1.1-S main table, genuine multi-seed (seed plumbing fixed)",
                             "R1.12,R5.3,R7.9", seed, root + dfile, a)
        elif which == "p11":
            # P1.1: main tables, 3 seeds, all datasets, 4 horizons.
            # ORDER cheap->expensive so the bulk of the evidence base finishes fast;
            # the huge-variate datasets (ECL 321, Traffic 862) run last.
            order = ["ETTh1", "ETTh2", "Exchange", "ILI", "ETTm1", "ETTm2",
                     "Weather", "ECL", "Traffic"]
            for name in order:
                seq = ILI_SEQ if name == "ILI" else DEFAULT_SEQ
                horizons = HORIZONS.get(name, DEFAULT_HORIZONS)
                _, root, dfile, _ = DATASETS[name]
                for seed in [1, 2, 3]:
                    for pl in horizons:
                        emit(f, f"p11_{name}_pl{pl}_s{seed}",
                             "P1.1 main table multi-seed", "R1.12,R5.3,R7.9", seed,
                             root + dfile, base_args(name, pl, seq, seed))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
