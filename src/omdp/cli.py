"""Unified Typer + Rich CLI for the Kirkification OMDP research pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError
from rich.panel import Panel
from rich.table import Table

from omdp import __version__
from omdp.config import OMDPConfig, load_config
from omdp.logging import console, err_console
from omdp.utils.common import ensure_dirs, list_images, set_seed

app = typer.Typer(
    name="omdp",
    help="The Kirkification Effect — Organic Memetic Data Pollution (OMDP) Research CLI.",
    no_args_is_help=True,
    rich_markup_mode="rich",
)

config_app = typer.Typer(
    name="config",
    help="Inspect and validate OMDP YAML configuration files.",
    no_args_is_help=True,
)
app.add_typer(config_app, name="config")

ConfigOption = Annotated[
    Path,
    typer.Option("--config", "-c", help="Path to YAML configuration file."),
]


def _load_config_or_exit(config_path: Path) -> OMDPConfig:
    try:
        return load_config(config_path)
    except FileNotFoundError as exc:
        err_console.print(f"[bold red]Config not found:[/bold red] {exc}")
        raise typer.Exit(code=1) from None
    except (ValidationError, ValueError) as exc:
        err_console.print(
            Panel.fit(str(exc), title="Invalid Configuration", border_style="red")
        )
        raise typer.Exit(code=1) from None


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"omdp {__version__}")
        raise typer.Exit()


@app.callback()
def app_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit.",
        ),
    ] = False,
) -> None:
    """OMDP command-line interface."""


# ---------------------------------------------------------------------------
# Config commands
# ---------------------------------------------------------------------------


@config_app.command("validate")
def config_validate(config: ConfigOption = Path("config.yaml")) -> None:
    """Validate config.yaml against the typed OMDP schema."""
    cfg = _load_config_or_exit(config)
    console.print(
        Panel.fit(
            f"[bold green]Valid configuration[/bold green]\n"
            f"Project: {cfg.project.name}\n"
            f"Base model: {cfg.training.base_model}\n"
            f"Alpha levels: {cfg.mixing.alpha_levels}\n"
            f"Seed: {cfg.project.seed} | Device: {cfg.project.device}",
            title=str(config),
            border_style="green",
        )
    )


@config_app.command("show")
def config_show(config: ConfigOption = Path("config.yaml")) -> None:
    """Print the resolved configuration (including defaults) as JSON."""
    cfg = _load_config_or_exit(config)
    console.print_json(cfg.model_dump_json(indent=2))


# ---------------------------------------------------------------------------
# Status / diagnostics
# ---------------------------------------------------------------------------


@app.command("status")
def status(config: ConfigOption = Path("config.yaml")) -> None:
    """Show workspace dataset counts, artifacts, and installed ML backends."""
    cfg = _load_config_or_exit(config)

    paths_table = Table(title="Workspace Artifacts", show_lines=False)
    paths_table.add_column("Stage / Artifact", style="cyan")
    paths_table.add_column("Path", style="dim")
    paths_table.add_column("Count / State", justify="right")

    dir_checks = [
        ("Clean portraits", Path(cfg.paths.clean_dir), "images"),
        ("Poisoned portraits", Path(cfg.paths.poisoned_dir), "images"),
        ("Reference target", Path(cfg.paths.reference_target_dir), "images"),
        ("Mixed splits", Path(cfg.paths.mixed_dir), "subdirs"),
        ("LoRA checkpoints", Path(cfg.paths.checkpoints_dir), "subdirs"),
        ("Eval outputs", Path(cfg.paths.eval_outputs_dir), "subdirs"),
        ("Sanitized dataset", Path(cfg.paths.sanitized_dir), "images"),
        ("Figures", Path(cfg.paths.figures_dir), "files"),
    ]

    for label, path, mode in dir_checks:
        if not path.exists():
            state = "[dim]missing[/dim]"
        elif mode == "images":
            n = len(list_images(path))
            state = f"[green]{n} images[/green]" if n else "[yellow]0 images[/yellow]"
        elif mode == "subdirs":
            n = sum(1 for p in path.iterdir() if p.is_dir())
            state = f"[green]{n} dirs[/green]" if n else "[yellow]0 dirs[/yellow]"
        else:
            n = sum(1 for p in path.iterdir() if p.is_file())
            state = f"[green]{n} files[/green]" if n else "[yellow]0 files[/yellow]"
        paths_table.add_row(label, str(path), state)

    console.print(paths_table)

    deps_table = Table(title="ML Backend Availability", show_lines=False)
    deps_table.add_column("Package", style="cyan")
    deps_table.add_column("Status")

    for pkg in ("torch", "diffusers", "transformers", "peft", "cv2", "mediapipe", "insightface", "cleanfid"):
        found = importlib.util.find_spec(pkg) is not None
        badge = "[green]installed[/green]" if found else "[yellow]missing[/yellow]"
        deps_table.add_row(pkg, badge)

    console.print(deps_table)


# ---------------------------------------------------------------------------
# Pipeline commands
# ---------------------------------------------------------------------------


@app.command("mock-data")
def mock_data(
    config: ConfigOption = Path("config.yaml"),
    clean_dir: Annotated[Path | None, typer.Option("--clean-dir", help="Clean output directory.")] = None,
    ref_dir: Annotated[Path | None, typer.Option("--ref-dir", help="Reference target output directory.")] = None,
    num_clean: Annotated[int, typer.Option("--num-clean", min=1, help="Number of synthetic clean portraits.")] = 12,
    num_ref: Annotated[int, typer.Option("--num-ref", min=1, help="Number of synthetic reference portraits.")] = 4,
    size: Annotated[int, typer.Option("--size", min=64, help="Square portrait resolution in pixels.")] = 512,
) -> None:
    """Generate synthetic geometric portraits and captions for local smoke testing."""
    from omdp.utils.mock_data import generate_mock_dataset

    cfg = _load_config_or_exit(config)
    out = generate_mock_dataset(
        clean_dir=clean_dir or cfg.paths.clean_dir,
        ref_target_dir=ref_dir or cfg.paths.reference_target_dir,
        num_clean=num_clean,
        num_ref=num_ref,
        size=size,
    )
    console.print(
        f"[bold green]Generated[/bold green] {out['clean_generated']} clean and "
        f"{out['ref_generated']} reference mock portraits."
    )


@app.command("synthesize")
def synthesize(
    config: ConfigOption = Path("config.yaml"),
    input_dir: Annotated[Path | None, typer.Option("--input-dir", help="Input directory of clean portraits.")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", help="Output directory for kirkified portraits.")] = None,
    limit: Annotated[int | None, typer.Option("--limit", min=1, help="Maximum number of images to process.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Override random seed.")] = None,
    blend_mode: Annotated[
        Literal["poisson", "feathered"] | None,
        typer.Option("--blend-mode", help="Compositing mode override."),
    ] = None,
) -> None:
    """Step 1: Synthesize morphologically contracted (Kirkified) portraits."""
    from omdp.pipeline.synthesize import process_dataset

    cfg = _load_config_or_exit(config)
    set_seed(seed if seed is not None else cfg.project.seed)

    stats = process_dataset(
        input_dir=input_dir or cfg.paths.clean_dir,
        output_dir=output_dir or cfg.paths.poisoned_dir,
        config=cfg,
        limit=limit,
        blend_mode=blend_mode,
    )
    console.print(
        f"[bold green]Synthesized[/bold green] {stats['success']}/{stats['total']} portraits "
        f"({stats['fallback']} fallback)."
    )


@app.command("metrics")
def metrics(
    eval_dir: Annotated[Path, typer.Argument(help="Directory of portrait images to evaluate.")],
    config: ConfigOption = Path("config.yaml"),
    ref_dir: Annotated[Path | None, typer.Option("--ref-dir", help="Clean reference directory for Clean-FID.")] = None,
    target_dir: Annotated[Path | None, typer.Option("--target-dir", help="Target identity reference directory.")] = None,
    out_json: Annotated[Path | None, typer.Option("--out-json", help="Save full JSON report to this path.")] = None,
) -> None:
    """Step 2: Compute FPR, ILS, and optional Clean-FID on an image directory."""
    from omdp.metrics import ComprehensiveMetricsPipeline

    cfg = _load_config_or_exit(config)
    pipeline = ComprehensiveMetricsPipeline(cfg, target_dir=target_dir)
    results = pipeline.evaluate_directory(eval_dir, ref_dir=ref_dir)

    table = Table(title=f"OMDP Metrics: {eval_dir}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Total Images", str(results["total_images"]))
    table.add_row("Faces Detected", str(results["faces_detected"]))

    fpr = results["fpr"]
    if fpr["mean"] is not None:
        table.add_row(
            "FPR (mean ± std / median)",
            f"{fpr['mean']:.4f} ± {fpr['std']:.4f} (med {fpr['median']:.4f})",
        )
    else:
        table.add_row("FPR", "N/A")

    ils = results["ils"]
    if ils["mean"] is not None:
        table.add_row("ILS (mean ± std)", f"{ils['mean']:.4f} ± {ils['std']:.4f}")
    else:
        table.add_row("ILS", "N/A")

    fid_val = results.get("fid")
    table.add_row("Clean-FID", f"{fid_val:.2f}" if fid_val is not None else "N/A")
    console.print(table)

    if out_json:
        ensure_dirs(out_json.parent)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        console.print(f"[green]Saved metrics JSON:[/green] {out_json}")


@app.command("mix")
def mix(
    config: ConfigOption = Path("config.yaml"),
    clean_dir: Annotated[Path | None, typer.Option("--clean-dir", help="Clean portraits directory.")] = None,
    poisoned_dir: Annotated[Path | None, typer.Option("--poisoned-dir", help="Poisoned portraits directory.")] = None,
    mixed_dir: Annotated[Path | None, typer.Option("--mixed-dir", help="Output root for mixed splits.")] = None,
    total_samples: Annotated[int | None, typer.Option("--total-samples", min=1, help="Samples per alpha split.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Override random seed.")] = None,
    alphas: Annotated[
        list[float] | None,
        typer.Option("--alpha", help="Repeat to override alpha levels (e.g. --alpha 0.0 --alpha 0.1)."),
    ] = None,
) -> None:
    """Step 3: Construct controlled dataset mixtures across contamination ratios."""
    from omdp.pipeline.mix import mix_all_splits

    cfg = _load_config_or_exit(config)
    resolved_seed = seed if seed is not None else cfg.mixing.random_seed
    set_seed(resolved_seed)

    try:
        summaries = mix_all_splits(
            config=cfg,
            clean_dir=clean_dir,
            poisoned_dir=poisoned_dir,
            mixed_dir=mixed_dir,
            total_samples=total_samples,
            seed=resolved_seed,
            alpha_levels=alphas,
        )
    except ValueError as exc:
        err_console.print(f"[bold red]Mixing failed:[/bold red] {exc}")
        raise typer.Exit(code=1) from None

    table = Table(title="Generated Mixed Splits")
    table.add_column("Alpha", justify="right", style="cyan")
    table.add_column("Clean", justify="right")
    table.add_column("Poisoned", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Directory", style="dim")

    for s in summaries:
        table.add_row(
            f"{s['alpha']:.2f}",
            str(s["clean_samples"]),
            str(s["poisoned_samples"]),
            str(s["total_samples"]),
            s["output_dir"],
        )
    console.print(table)


@app.command("train")
def train(
    config: ConfigOption = Path("config.yaml"),
    data_dir: Annotated[Path | None, typer.Option("--data-dir", help="Single mixed split directory with metadata.jsonl.")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", help="Checkpoint output directory for single split.")] = None,
    all_alphas: Annotated[bool, typer.Option("--all-alphas", help="Train LoRA checkpoints for every alpha_* split.")] = False,
    max_steps: Annotated[int | None, typer.Option("--max-steps", min=1, help="Override max training steps.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", min=0, help="Override random seed.")] = None,
) -> None:
    """Step 4: Fine-tune LoRA weights on one split or across all alpha tiers."""
    if not all_alphas and (data_dir is None or output_dir is None):
        err_console.print(
            "[bold red]Missing arguments:[/bold red] Provide both --data-dir and --output-dir, or pass --all-alphas."
        )
        raise typer.Exit(code=2)

    cfg = _load_config_or_exit(config)
    set_seed(seed if seed is not None else cfg.project.seed)

    try:
        from omdp.pipeline.train import train_all_alphas, train_lora
    except ModuleNotFoundError as exc:
        err_console.print(
            f"[bold red]Missing ML dependency:[/bold red] {exc.name}. "
            "Install the ML stack with: [cyan]uv pip install -e '.[ml]'[/cyan]"
        )
        raise typer.Exit(code=1) from None

    if all_alphas:
        train_all_alphas(config=cfg, max_steps_override=max_steps)
        console.print("[bold green]Finished training all alpha checkpoints.[/bold green]")
        return

    assert data_dir is not None and output_dir is not None
    train_lora(
        data_dir=data_dir,
        output_dir=output_dir,
        config=cfg,
        max_steps_override=max_steps,
    )
    console.print(f"[bold green]Saved LoRA checkpoint:[/bold green] {output_dir}")


@app.command("eval")
def evaluate(
    config: ConfigOption = Path("config.yaml"),
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Evaluate existing images without running diffusion.")] = False,
) -> None:
    """Step 5: Run batch neutral-prompt inference and quantitative evaluation."""
    from omdp.pipeline.evaluate import run_evaluation_across_alphas

    cfg = _load_config_or_exit(config)
    results = run_evaluation_across_alphas(cfg, dry_run=dry_run)

    table = Table(title="Evaluation Summary Across Alpha Tiers")
    table.add_column("Cohort", style="cyan")
    table.add_column("FPR (mean)", justify="right")
    table.add_column("ILS (mean)", justify="right")
    table.add_column("Clean-FID", justify="right")
    table.add_column("Detected", justify="right")

    for tag, row in sorted(results["alpha_experiments"].items()):
        fpr_s = f"{row['fpr_mean']:.4f}" if row["fpr_mean"] is not None else "N/A"
        ils_s = f"{row['ils_mean']:.4f}" if row["ils_mean"] is not None else "N/A"
        fid_s = f"{row['fid']:.2f}" if row["fid"] is not None else "N/A"
        table.add_row(tag, fpr_s, ils_s, fid_s, f"{row['faces_detected']}/{row['total_images']}")

    console.print(table)


@app.command("sanitize")
def sanitize(
    config: ConfigOption = Path("config.yaml"),
    input_dir: Annotated[Path | None, typer.Option("--input-dir", help="Contaminated directory to sanitize.")] = None,
    clean_ref_dir: Annotated[Path | None, typer.Option("--clean-ref-dir", help="Clean reference directory for calibration.")] = None,
    sanitized_dir: Annotated[Path | None, typer.Option("--sanitized-dir", help="Output directory for retained clean images.")] = None,
    quarantine_dir: Annotated[Path | None, typer.Option("--quarantine-dir", help="Output directory for quarantined outliers.")] = None,
    k_sigma: Annotated[float | None, typer.Option("--k-sigma", help="Outlier threshold multiplier k (overrides config).")] = None,
    out_json: Annotated[Path | None, typer.Option("--out-json", help="Path to write audit JSON.")] = Path("results/sanitizer_audit.json"),
) -> None:
    """Step 6: Run the FPR outlier defense filter to quarantine contracted samples."""
    from omdp.pipeline.sanitize import run_sanitizer

    cfg = _load_config_or_exit(config)
    if input_dir is None:
        default_split = Path(cfg.paths.mixed_dir) / "alpha_0.10"
        input_dir = default_split if default_split.exists() else Path(cfg.paths.poisoned_dir)

    audit = run_sanitizer(
        config=cfg,
        input_dir=input_dir,
        clean_ref_dir=clean_ref_dir,
        sanitized_dir=sanitized_dir,
        quarantine_dir=quarantine_dir,
        k_sigma=k_sigma,
        out_json=out_json,
    )
    console.print(
        f"[bold green]Sanitized[/bold green] {input_dir}: retained {audit['sanitized_retained']}, "
        f"quarantined {audit['quarantined_rejected']} (tau={audit['threshold']:.4f})."
    )


@app.command("plot")
def plot(
    config: ConfigOption = Path("config.yaml"),
    summary_json: Annotated[Path | None, typer.Option("--summary-json", help="Path to evaluation_summary.json.")] = None,
    eval_dir: Annotated[Path | None, typer.Option("--eval-dir", help="Directory containing eval outputs.")] = None,
    figures_dir: Annotated[Path | None, typer.Option("--figures-dir", help="Output directory for figures.")] = None,
) -> None:
    """Step 7: Render publication-ready PDF and PNG figures."""
    from omdp.pipeline.plot import generate_all_figures

    cfg = _load_config_or_exit(config)
    created = generate_all_figures(
        config=cfg,
        summary_json=summary_json,
        eval_dir=eval_dir,
        figures_dir=figures_dir,
    )
    if created:
        console.print(f"[bold green]Generated {len(created)} figure(s):[/bold green]")
        for fig_path in created:
            console.print(f"  • {fig_path}")
    else:
        console.print("[yellow]No figures were generated (missing upstream inputs).[/yellow]")


# ---------------------------------------------------------------------------
# End-to-end orchestrators
# ---------------------------------------------------------------------------


@app.command("run")
def run_pipeline(
    config: ConfigOption = Path("config.yaml"),
    from_step: Annotated[int, typer.Option("--from-step", min=1, max=7, help="First pipeline step (1-7).")] = 1,
    to_step: Annotated[int, typer.Option("--to-step", min=1, max=7, help="Last pipeline step (1-7).")] = 7,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Skip diffusion inference in Step 5.")] = False,
) -> None:
    """Execute the OMDP experimental pipeline end-to-end or across a step range."""
    if from_step > to_step:
        err_console.print("[bold red]Invalid step range:[/bold red] --from-step must be <= --to-step.")
        raise typer.Exit(code=2)

    cfg = _load_config_or_exit(config)
    ensure_dirs(
        cfg.paths.clean_dir,
        cfg.paths.poisoned_dir,
        cfg.paths.reference_target_dir,
        cfg.paths.mixed_dir,
        cfg.paths.checkpoints_dir,
        cfg.paths.eval_outputs_dir,
        cfg.paths.sanitized_dir,
        cfg.paths.figures_dir,
        Path(cfg.paths.results_file).parent,
    )

    step_titles = {
        1: "Synthesize Poisoned Kirkified Portraits",
        2: "Compute Baseline Cohort Metrics",
        3: "Construct Controlled Contamination Mixtures",
        4: "Train LoRA Across Alpha Tiers",
        5: "Batch Inference & Quantitative Evaluation",
        6: "Run OMDP Outlier Defense Sanitizer",
        7: "Render Publication Figures",
    }

    for step in range(from_step, to_step + 1):
        console.rule(f"[bold cyan]Step {step}: {step_titles[step]}[/bold cyan]")
        if step == 1:
            synthesize(config=config)
        elif step == 2:
            metrics(
                eval_dir=Path(cfg.paths.clean_dir),
                config=config,
                out_json=Path("results/clean_metrics.json"),
            )
            if list_images(cfg.paths.poisoned_dir):
                metrics(
                    eval_dir=Path(cfg.paths.poisoned_dir),
                    config=config,
                    out_json=Path("results/poisoned_metrics.json"),
                )
        elif step == 3:
            mix(config=config)
        elif step == 4:
            train(config=config, all_alphas=True)
        elif step == 5:
            evaluate(config=config, dry_run=dry_run)
        elif step == 6:
            sanitize(config=config)
        elif step == 7:
            plot(config=config)

    console.print("[bold green]Pipeline execution completed successfully.[/bold green]")


@app.command("smoke-test")
def smoke_test(
    config: ConfigOption = Path("config.yaml"),
    num_clean: Annotated[int, typer.Option("--num-clean", min=3)] = 8,
    num_ref: Annotated[int, typer.Option("--num-ref", min=1)] = 2,
    limit: Annotated[int, typer.Option("--limit", min=1)] = 4,
    total_samples: Annotated[int, typer.Option("--total-samples", min=2)] = 6,
) -> None:
    """Run rapid end-to-end verification using synthetic mock portraits (no LoRA training)."""
    cfg = _load_config_or_exit(config)
    console.rule("[bold cyan]OMDP Smoke Test[/bold cyan]")

    mock_data(config=config, num_clean=num_clean, num_ref=num_ref)
    synthesize(config=config, limit=limit)
    metrics(
        eval_dir=Path(cfg.paths.clean_dir),
        config=config,
        out_json=Path("results/smoke_metrics.json"),
    )
    mix(config=config, total_samples=total_samples)
    evaluate(config=config, dry_run=True)
    sanitize(config=config, input_dir=Path(cfg.paths.poisoned_dir))
    plot(config=config)

    console.print("[bold green]Smoke test completed successfully.[/bold green]")


def main() -> None:
    """Console script entry point."""
    app()


if __name__ == "__main__":
    main()
