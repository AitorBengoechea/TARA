import numpy as np
import pandas as pd
import pytest

from core.data.input_pdos import PhononSpectra
from core.data.spectra_ensemble import (
    EnsembleGeneration,
    SamplingBlock,
    SpectraEnsemble,
)


def _generation(n_samples: int = 3, *, variable_coupling: str = "coupled") -> EnsembleGeneration:
    """Generation for the current workflow.

    Parameters
    ----------
    n_samples : int, optional
        Number of stochastic samples to generate or select.
    variable_coupling : str, optional
        Configuration of spatial and amplitude multiplier coupling.

    Returns
    -------
    EnsembleGeneration
        Calculated result in the declared return type.
    """
    return EnsembleGeneration(
        amplitude_method="fast",
        spatial_method="diffeomorphic",
        max_energy_shift_mev=4.0,
        max_amplitude_shift_pct=10.0,
        n_samples=n_samples,
        grid_partition_method="manual",
        manual_energy_ranges=((0.0, 0.02), (0.02, 0.04)),
        domain_splitting_strategy="fixed",
        correlation_strategy="random_group",
        variable_coupling=variable_coupling,
        shared_grid_structure=True,
        freeze_origin=True,
    )


def _reference() -> PhononSpectra:
    """Reference for the current workflow.

    Returns
    -------
    PhononSpectra
        Calculated result in the declared return type.
    """
    grid = np.array([0.0, 0.01, 0.02, 0.03, 0.04])
    density = np.array([0.0, 10.0, 20.0, 10.0, 0.0])
    return PhononSpectra(pd.Series(density, index=grid))


def _ensemble() -> SpectraEnsemble:
    """Ensemble for the current workflow.

    Returns
    -------
    SpectraEnsemble
        Calculated result in the declared return type.
    """
    reference = _reference()
    energy_grid = reference.energy_grid
    base = reference.density_values
    density_matrix = np.vstack(
        [
            base,
            base * np.array([1.0, 0.9, 1.1, 1.0, 1.0]),
            base,
        ]
    )
    density_matrix[0, -1] = 0.0
    density_matrix[2, -1] = 0.0

    block = SamplingBlock(
        start_index=0,
        end_index=3,
        boundaries=np.array([[0.0, 0.02], [0.02, 0.04]]),
        spatial_multipliers=np.array([[-0.5], [0.0], [0.75]]),
        amplitude_multipliers=None,
    )

    return SpectraEnsemble(
        energy_grid=energy_grid,
        density_matrix=density_matrix,
        generation=_generation(),
        sample_lengths=np.array([4, 5, 4]),
        sampling_blocks=[block],
        reference=reference,
    )


def test_spectra_ensemble_uses_dense_sample_by_energy_storage():
    """
    Test the canonical dense ensemble representation and right-side padding.

    Verifies that SpectraEnsemble:
    - Exposes samples as DataFrame rows and energy values as columns.
    - Retains the longest canonical energy grid without interpolation.
    - Stores shorter physical supports as right-side zero padding.
    """
    ensemble = _ensemble()

    assert ensemble.n_samples == 3
    assert ensemble.pdos.shape == (3, 5)
    # Check the expected numerical agreement within the declared tolerance.
    np.testing.assert_allclose(ensemble.pdos.columns.to_numpy(), ensemble.energy_grid)
    assert ensemble.pdos.index.tolist() == [0, 1, 2]
    assert ensemble.pdos.iloc[0, -1] == 0.0
    assert ensemble.pdos.iloc[2, -1] == 0.0


def test_spectra_ensemble_reconstructs_only_physical_sample_support():
    """
    Test lazy PhononSpectra reconstruction from a padded ensemble row.

    Verifies that:
    - ``ensemble[i]`` returns a PhononSpectra instance.
    - Right-side ensemble padding is removed using the stored sample length.
    - The baseline reference remains separate from stochastic sample indexing.
    """
    ensemble = _ensemble()

    sample = ensemble[0]

    assert isinstance(sample, PhononSpectra)
    assert len(sample.energy_grid) == 4
    assert len(ensemble[-1].energy_grid) == 4
    assert ensemble.reference is not None
    assert ensemble.reference is not sample
    assert len(ensemble) == ensemble.generation.n_samples


def test_sampling_block_preserves_compact_immutable_provenance():
    """
    Test compact stochastic storage for perfectly correlated sampling blocks.

    Verifies that SamplingBlock:
    - Keeps random-group state in the compact ``(N, 1)`` representation.
    - Uses ``amplitude_multipliers=None`` to represent variable coupling.
    - Protects persisted provenance arrays from mutation.
    """
    ensemble = _ensemble()
    block = ensemble.sampling_blocks[0]

    assert block.spatial_multipliers.shape == (3, 1)
    assert block.amplitude_multipliers is None
    assert block.boundaries.flags.writeable is False
    assert block.spatial_multipliers.flags.writeable is False

    # Confirm that invalid inputs trigger the documented failure path.
    with pytest.raises(ValueError):
        block.spatial_multipliers[0, 0] = 0.0


def test_sample_info_is_derived_from_normalized_multiplier_state():
    """
    Test lazy conversion of compact multipliers into physical provenance.

    Verifies that SpectraEnsemble.sample_info:
    - Broadcasts a compact random-group multiplier across all domains.
    - Converts spatial multipliers to meV using EnsembleGeneration.
    - Reuses the same state for amplitude perturbations when variables are coupled.
    """
    ensemble = _ensemble()
    info = ensemble.sample_info

    assert info.index.tolist() == [0, 1, 2]
    assert info.loc[0, "energy_shift_mev"] == (-2.0, -2.0)
    assert info.loc[0, "amplitude_shift_pct"] == (-5.0, -5.0)
    assert info.loc[2, "energy_shift_mev"] == (3.0, 3.0)
    assert info.loc[2, "amplitude_shift_pct"] == (7.5, 7.5)


def test_spectra_ensemble_rejects_incomplete_sampling_block_coverage():
    """
    Test that every stochastic sample must be covered exactly once by provenance.
    """
    reference = _reference()
    block = SamplingBlock(
        start_index=0,
        end_index=2,
        boundaries=np.array([[0.0, 0.04]]),
        spatial_multipliers=np.zeros((2, 1)),
    )

    # Confirm that invalid inputs trigger the documented failure path.
    with pytest.raises(ValueError, match="cover every ensemble sample"):
        SpectraEnsemble(
            energy_grid=reference.energy_grid,
            density_matrix=np.vstack([reference.density_values] * 3),
            generation=_generation(),
            sample_lengths=np.array([5, 5, 5]),
            sampling_blocks=[block],
            reference=reference,
        )

@pytest.mark.parametrize("index", [0, 1, -1])
def test_ordered_sample_matches_constructor_exactly(index):
    ensemble = _ensemble()
    row = index % len(ensemble)
    n = len(ensemble[row].energy_grid)
    expected = PhononSpectra(pd.Series(ensemble.pdos.iloc[row, :n].to_numpy(),
                                      index=ensemble.energy_grid[:n]))
    actual = ensemble[index]
    pd.testing.assert_series_equal(actual.pdos, expected.pdos, check_exact=True)
    assert actual.density_values.tobytes() == expected.density_values.tobytes()
    assert actual.original_starts_at_zero == expected.original_starts_at_zero
    before = ensemble.pdos.copy(deep=True)
    actual.pdos.iloc[1] = -1.
    pd.testing.assert_frame_equal(ensemble.pdos, before)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.])
def test_ordered_sample_still_validates_density(bad):
    from core.data.input_pdos import PhononSpectraError
    ensemble = _ensemble()
    ensemble._density_matrix[0, 1] = bad
    with pytest.raises(PhononSpectraError):
        ensemble[0]

@pytest.mark.parametrize("index", [True, np.bool_(False), 1.0, 1.2, "1"])
def test_sample_indices_reject_nonintegers(index):
    ensemble = _ensemble()
    for get in (ensemble.sample, ensemble.sample_generation, ensemble.__getitem__):
        with pytest.raises(TypeError):
            get(index)


def test_numpy_integer_indices_and_negative_indices():
    ensemble = _ensemble()
    np.testing.assert_array_equal(ensemble[np.int64(-1)].density_values,
                                  ensemble[2].density_values)


def test_public_constructor_and_pdos_do_not_alias_sample_storage():
    template = _ensemble()
    grid = template.energy_grid
    matrix = template.pdos.to_numpy(copy=True)
    lengths = np.array([4, 5, 4])
    ensemble = SpectraEnsemble(grid, matrix, template.generation, lengths,
                               template.sampling_blocks)
    expected = ensemble.pdos.copy()
    matrix[:] = -1.
    grid[:] = -1.
    lengths[:] = 2
    table = ensemble.pdos
    table.iloc[0, 1] = -1.
    table.columns = np.arange(table.shape[1])
    pd.testing.assert_frame_equal(ensemble.pdos, expected)
    assert len(ensemble[0].energy_grid) == 4


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.])
def test_constructor_rejects_nonphysical_density(bad):
    template = _ensemble()
    matrix = template.pdos.to_numpy(copy=True)
    matrix[0, 1] = bad
    with pytest.raises(ValueError, match="finite nonnegative"):
        SpectraEnsemble(template.energy_grid, matrix, template.generation,
                        [4, 5, 4], template.sampling_blocks)


@pytest.mark.parametrize("lengths", [[4.5, 5, 4], [True, True, True]])
def test_constructor_rejects_nonintegral_support(lengths):
    template = _ensemble()
    with pytest.raises(ValueError, match="integers"):
        SpectraEnsemble(template.energy_grid, template.pdos.to_numpy(),
                        template.generation, lengths, template.sampling_blocks)


def test_constructor_rejects_nonzero_padding_and_zero_rows():
    template = _ensemble()
    matrix = template.pdos.to_numpy(copy=True)
    matrix[0, -1] = 1.
    with pytest.raises(ValueError, match="zero beyond"):
        SpectraEnsemble(template.energy_grid, matrix, template.generation,
                        [4, 5, 4], template.sampling_blocks)
    matrix[0, :] = 0.
    with pytest.raises(ValueError, match="positive density"):
        SpectraEnsemble(template.energy_grid, matrix, template.generation,
                        [4, 5, 4], template.sampling_blocks)


def test_pdos_snapshots_do_not_share_numpy_storage():
    template = _ensemble()
    # The sampler can transfer a non-contiguous matrix with unused capacity.
    storage = np.empty((3, 8))
    matrix = storage[:, :5]
    matrix[:] = template.pdos.to_numpy()
    ensemble = SpectraEnsemble(template.energy_grid, matrix, template.generation,
                               [4, 5, 4], template.sampling_blocks,
                               _take_ownership=True)
    first, second = ensemble.pdos, ensemble.pdos
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert isinstance(first.index, pd.RangeIndex)
    assert first.index.name == "Sample_Index"
    assert first.columns.name == "Energy_eV"
    values = first.to_numpy(copy=False)
    energies = first.columns.to_numpy(copy=False)
    assert not np.shares_memory(values, matrix)
    assert not np.shares_memory(values, second.to_numpy(copy=False))
    assert not np.shares_memory(energies, ensemble._energy_grid)
    assert not np.shares_memory(energies, second.columns.to_numpy(copy=False))
    # Even explicitly making a pandas read-only NumPy view writable must
    # not let edits leak into the source ensemble or another snapshot.
    values.setflags(write=True)
    energies.setflags(write=True)
    values[0, 1] = -1.0
    energies[0] = -1.0
    pd.testing.assert_frame_equal(ensemble.pdos, second, check_exact=True)
    pd.testing.assert_frame_equal(second, template.pdos, check_exact=True)


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("shortened", [False, True])
def test_chunked_validation_preserves_physical_rows(layout, shortened):
    # More than one validation chunk; nonuniform widths and a positive origin.
    grid = np.linspace(0.01, 0.2, 2220) ** 2
    n_samples = 120
    lengths = np.full(n_samples, grid.size, dtype=np.int64)
    if shortened:
        lengths[::2] = 2
        lengths[1::4] = grid.size - 7
    rows = np.ones((n_samples, grid.size), order="F" if layout == "F" else "C")
    if layout == "strided":
        rows = np.ones((n_samples, grid.size + 8))[:, :grid.size]
    rows[np.arange(grid.size)[None, :] >= lengths[:, None]] = 0.0
    before = rows.copy()
    SpectraEnsemble._validate_sample_arrays(grid, rows, lengths, n_samples)
    np.testing.assert_array_equal(rows, before)
    # Detect a fault in the final chunk and in a padded column.
    rows[-2, -1] = np.nan
    with pytest.raises(ValueError, match="finite nonnegative"):
        SpectraEnsemble._validate_sample_arrays(grid, rows, lengths, n_samples)
    rows[-2, -1] = before[-2, -1]
    if shortened:
        rows[-2, -1] = 1.0
        with pytest.raises(ValueError, match="zero beyond"):
            SpectraEnsemble._validate_sample_arrays(grid, rows, lengths, n_samples)


def test_validation_excludes_overflowing_interval_into_padding():
    grid = np.array([0.0, 1.0, 1e308])
    rows = np.array([[1.0, 10.0, 0.0]])
    # The last physical density is nonzero, but the huge padded interval
    # does not enter the integral. The same interval is invalid if physical.
    SpectraEnsemble._validate_sample_arrays(grid, rows, np.array([2]), 1)
    with pytest.raises(ValueError, match="finite positive density integral"):
        SpectraEnsemble._validate_sample_arrays(grid, rows, np.array([3]), 1)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.0])
def test_validation_rejects_nonphysical_padding(bad):
    grid = np.array([0.0, 0.01, 0.02])
    rows = np.array([[1.0, 1.0, bad]])
    with pytest.raises(ValueError, match="finite nonnegative"):
        SpectraEnsemble._validate_sample_arrays(grid, rows, np.array([2]), 1)
