"""Measure one deterministic replay case without adding timing assertions to CI."""

import argparse
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy

from core.config import TaraConfig
from core.data.input_pdos import PhononSpectra
from core.math_engine.bspline_fit import BsplineFitter
from core.sampler.concrete_samplers import TaraSampler
from input_output.factory import load_file_object


def reference_spectrum(path: Path | None) -> PhononSpectra:
    """Load a physical fixture or return a 121-point synthetic reference.

    Parameters
    ----------
    path : pathlib.Path or None
        Optional path to an NCMAT, LEAPR, or CSV spectrum.

    Returns
    -------
    PhononSpectra
        Standardized, normalized reference spectrum.
    """
    if path is not None:
        _, density = load_file_object(path)
    else:
        energy = np.linspace(0.0, 0.12, 121)
        values = np.exp(-((energy - 0.035) / 0.012) ** 2)
        values += np.exp(-((energy - 0.082) / 0.015) ** 2)
        values[0] = 0.0
        density = pd.Series(values, index=energy)
    return PhononSpectra(density)


def timed_call(operation, *args, **kwargs):
    """Time one operation using a monotonic wall clock.

    Parameters
    ----------
    operation : callable
        Operation to measure.
    *args, **kwargs
        Arguments passed to the operation.

    Returns
    -------
    tuple
        Operation result and elapsed seconds.
    """
    start = perf_counter()
    result = operation(*args, **kwargs)
    return result, perf_counter() - start


def compare_rows(actual, original):
    """Summarize numerical agreement without a second full scratch matrix.

    Parameters
    ----------
    actual : SpectrumBatch
        Reconstructed density matrix.
    original : numpy.ndarray
        Original ensemble densities on the same grid.

    Returns
    -------
    tuple
        Maximum absolute error, relative error, and failed row count.
    """
    absolute_max = relative_max = 0.0
    failed = 0
    for start in range(0, len(original), 512):
        expected = original[start:start + 512]
        observed = actual.density[start:start + 512, :original.shape[1]]
        error = np.abs(observed - expected)
        absolute_max = max(absolute_max, float(error.max()))
        # Relative error near exact zeros is measured against the density atol.
        relative = error / np.maximum(np.abs(expected), 1e-12)
        relative_max = max(relative_max, float(relative.max()))
        failed += int(np.count_nonzero(np.any(error > 1e-12 + 1e-12 * np.abs(expected), axis=1)))
    return absolute_max, relative_max, failed


def measure(sampler, make_sampler, args, metrics):
    """Measure one warm repetition and compare replay with generation.

    Parameters
    ----------
    sampler : TaraSampler
        Initialized sampler with warmed numerical operators.
    make_sampler : callable
        Constructor used for cold replay.
    args : argparse.Namespace
        Case size, methods, and batch size.
    metrics : dict of lists
        Accumulated timings in seconds for each phase.

    Returns
    -------
    tuple
        Maximum absolute and relative density errors and number of failed rows.
    """
    draw = sampler._draw_block_multipliers
    draw_times = []

    def measured_draw(*args, **kwargs):
        """Record time spent drawing multipliers for one topology block."""
        result, elapsed = timed_call(draw, *args, **kwargs)
        draw_times.append(elapsed)
        return result

    with patch.object(sampler._vibration_sampler, "_draw_block_multipliers", measured_draw):
        ensemble, elapsed = timed_call(sampler.generate_ensemble, batch_size=args.batch_size)
    metrics["generation"].append(elapsed)
    metrics["design"].append(sum(draw_times))
    metrics["generation_excluding_draws"].append(elapsed - sum(draw_times))
    block = ensemble.sampling_blocks[0]
    state = dict(boundaries=block.boundaries, spatial_multipliers=block.spatial_multipliers,
                 amplitude_multipliers=block.amplitude_multipliers)
    row = {key: value[0] if key.endswith("multipliers") else value for key, value in state.items()}
    for _ in range(7):
        _, elapsed = timed_call(sampler.reconstruct_sample, **row)
        metrics["single"].append(elapsed)

    cold, elapsed = timed_call(make_sampler)
    _, replay_elapsed = timed_call(cold.reconstruct_sample, **row)
    metrics["cold_single"].append(elapsed + replay_elapsed)
    del cold

    replay, elapsed = timed_call(sampler.reconstruct_batch, **state, batch_size=args.batch_size)
    metrics["batch"].append(elapsed)
    comparison = compare_rows(replay, ensemble.pdos.to_numpy())
    del replay, ensemble

    indices = np.random.default_rng(42).integers(0, args.samples, min(args.samples, 512))
    selection = {
        key: value[indices] if key.endswith("multipliers") else value for key, value in state.items()
    }
    _, elapsed = timed_call(sampler.reconstruct_batch, **selection, batch_size=args.batch_size)
    metrics["random_batch"].append(elapsed)
    return comparison


def benchmark(args):
    """Warm the engines, repeat one case, and return a reproducible report.

    Parameters
    ----------
    args : argparse.Namespace
        Dataset and numerical configuration for the case.

    Returns
    -------
    dict
        Environment, median phase timings, process peak RSS and error statistics.
    """
    reference = reference_spectrum(args.reference)
    config = TaraConfig(n_samples=args.samples, max_energy_shift_mev=1.5,
                        max_amplitude_shift_pct=5.0)

    def make_sampler():
        """Initialize an independent sampler for this reference and method pair."""
        return TaraSampler(config, reference, args.amplitude, args.spatial)

    amp_fit = BsplineFitter.find_best_n_splines
    fit_times = []

    def measured_fit(self, *args, **kwargs):
        """Record the portion of initialization spent fitting the baseline."""
        result, elapsed = timed_call(amp_fit, self, *args, **kwargs)
        fit_times.append(elapsed)
        return result

    warmup = TaraSampler(TaraConfig(n_samples=2, max_energy_shift_mev=1.5,
                                    max_amplitude_shift_pct=5.0),
                         reference, args.amplitude, args.spatial)
    warmup.generate_ensemble()
    del warmup

    init_times = []
    metrics = {phase: [] for phase in ("single", "cold_single", "generation",
                                       "generation_excluding_draws", "design",
                                       "batch", "random_batch")}
    with patch.object(BsplineFitter, "find_best_n_splines", measured_fit):
        for _ in range(args.repeats):
            sampler, duration = timed_call(make_sampler)
            init_times.append(duration)
    errors = [measure(sampler, make_sampler, args, metrics) for _ in range(args.repeats)]
    timings = {phase: median(values) for phase, values in metrics.items()}
    timings["initialization"] = median(init_times)
    timings["precise_fit"] = median(fit_times) if fit_times else 0.0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(
        reference=str(args.reference or "synthetic"), samples=args.samples,
        points=reference.energy_grid.size, domains=sampler.partitioner.max_partitions,
        amplitude=args.amplitude, spatial=args.spatial, batch_size=args.batch_size,
        repeats=args.repeats, python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, machine=platform.machine(),
        threads={key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        seconds=timings,
        batch_seconds_per_sample=timings["batch"] / args.samples,
        batch_samples_per_second=args.samples / timings["batch"],
        random_selection_size=min(args.samples, 512),
        peak_rss_mib=rss / (1024 ** (2 if sys.platform == "darwin" else 1)),
        max_absolute_error=max(row[0] for row in errors),
        max_relative_error=max(row[1] for row in errors),
        failed_comparisons=sum(row[2] for row in errors),
        compared_spectra=args.samples * args.repeats,
    )


def main() -> None:
    """Run one benchmark case and print machine-readable results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude", choices=("fast", "precise"), default="fast")
    parser.add_argument("--spatial", choices=("diffeomorphic", "crossfade"), default="diffeomorphic")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if min(args.samples, args.batch_size, args.repeats) <= 0:
        parser.error("sample count, batch size and repetitions must be positive")
    print(json.dumps(benchmark(args), indent=2))


if __name__ == "__main__":
    main()
