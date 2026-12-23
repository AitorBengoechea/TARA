"""Real native component export acceptance on intact PE and graphite."""

from hashlib import sha256
from pathlib import Path
import warnings

import NCrystal as NC
from NCrystal import ncmat2endf
import numpy as np
import pytest

from core.data.input_pdos import PhononSpectra
from input_output.ncrystal.core import NCrystalFile
from processing.backends.ncrystal_processor import NcrystalProcessor
from processing.validators.endf_validator import ValidatedTslPath, make_endf_parser


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PE = FIXTURES / "ncrystal_tsl_HinCH2.ncmat"
GRAPHITE = FIXTURES / "C_sg194_pyrolytic_graphite.ncmat"
TEMPERATURE = 293.6


def _cfg(path):
    return f"{path};temp={TEMPERATURE!r}K"


def _composition(info):
    return {
        atom.elementName(): (
            fraction, atom.Z(), atom.averageMassAMU(), atom.coherentScatLen(),
            atom.incoherentXS(), atom.captureXS(),
        )
        for fraction, atom in info.composition
    }


def _direct_outputs(source, directory, material_name, expected, *, elastic_mode="mixed"):
    """Independent native call, retaining its original per-element outputs."""
    directory.mkdir()
    summary = ncmat2endf.ncmat2endf(
        ncmat_cfg=_cfg(source), material_name=material_name,
        elastic_mode=elastic_mode, force=True, outdir=str(directory), verbosity=0,
    )
    assert len(summary["files"]) == len(expected)
    files = {item["component"]: directory / item["file"] for item in summary["files"]}
    assert set(files) == expected
    return files


def _assert_selected(processor, source, material_name, expected, label, za, output):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = processor.generate_sab_tape(
            str(source), TEMPERATURE, material_name, str(output),
            expected_atom_label=label, return_validated_path=True,
        )
    assert not any("Mixed elastic mode" in str(w.message) for w in caught)
    assert isinstance(result, ValidatedTslPath)
    assert result == str(output)
    # No tolerance or alternate scientific model: the selected tape is the
    # native direct component tape generated from exactly the same material.
    assert output.read_bytes() == expected.read_bytes()
    parsed = make_endf_parser().parsefile(str(output))
    assert parsed[1][451]["ZA"] == za
    assert parsed[7][4]["ZA"] == za
    if 2 in parsed[7]:
        assert parsed[7][2]["ZA"] == za
    # Compare scientific inelastic records rather than comments or filenames.
    digest = sha256()
    with output.open("rb") as stream:
        for record in stream:
            if record[70:72] == b" 7" and record[72:75] == b"  4":
                digest.update(record)
    assert digest.digest() != sha256().digest()
    return digest.hexdigest()


@pytest.fixture(scope="module")
def pe_reference_outputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("pe_reference") / "direct"
    return _direct_outputs(PE, directory, "reference", {"C", "H"}, elastic_mode="scaled")


@pytest.mark.integration
@pytest.mark.parametrize("label,za", [("H", 1000), ("C", 6000)])
def test_pe_native_reference_and_selected_perturbation(tmp_path, label, za, pe_reference_outputs):
    """Validate both labels, with target-only VDOS changes in intact PE."""
    original = PE.read_bytes()
    before = NC.createInfo(_cfg(PE))
    before_composition = _composition(before)
    assert set(before_composition) == {"C", "H"}
    processor = NcrystalProcessor(
        base_ncmat_file=str(PE), temperature=TEMPERATURE, temp_dir=str(tmp_path),
    )
    reference_digest = _assert_selected(
        processor, PE, "reference", pe_reference_outputs[label], label, za,
        tmp_path / "reference.endf",
    )

    # Diagnostic perturbation only: a smooth positive reweighting, followed
    # by the unchanged TARA spectrum preparation and normalization.
    source_pdos = NCrystalFile.from_file(str(PE)).pdos_for_atom(label)
    spectrum = PhononSpectra(source_pdos * (1.0 + 0.2 * np.linspace(0, 1, len(source_pdos))))
    temporary, target, _, _ = processor.prepare_sample_material(1, spectrum, atom_label=label)
    try:
        assert target == label
        after = NC.createInfo(_cfg(temporary))
        assert _composition(after) == before_composition
        assert after.density == before.density
        assert before.isSinglePhase() and after.isSinglePhase()
        assert after.stateOfMatter() == before.stateOfMatter()
        assert after.hasStructureInfo() == before.hasStructureInfo()
        assert after.hasAtomInfo() == before.hasAtomInfo()
        dynamics_before = {di.atomData.elementName(): di for di in before.dyninfos}
        dynamics_after = {di.atomData.elementName(): di for di in after.dyninfos}
        assert set(dynamics_before) == set(dynamics_after) == {"C", "H"}
        fixed = "C" if label == "H" else "H"
        np.testing.assert_array_equal(
            dynamics_after[fixed].vdosOrigEgrid(), dynamics_before[fixed].vdosOrigEgrid(),
        )
        np.testing.assert_array_equal(
            dynamics_after[fixed].vdosOrigDensity(), dynamics_before[fixed].vdosOrigDensity(),
        )
        assert not np.array_equal(
            dynamics_after[label].vdosOrigDensity(), dynamics_before[label].vdosOrigDensity(),
        )
        expected = _direct_outputs(
            temporary, tmp_path / "direct_perturbed", "perturbed", {"C", "H"},
            elastic_mode="scaled",
        )
        perturbed_digest = _assert_selected(
            processor, temporary, "perturbed", expected[label], label, za,
            tmp_path / "perturbed.endf",
        )
        assert perturbed_digest != reference_digest
    finally:
        processor.cleanup_analysis_file(temporary)

    assert not Path(temporary).exists()
    assert PE.read_bytes() == original


@pytest.mark.integration
def test_graphite_legacy_and_explicit_component_match_native_tape(tmp_path):
    """The existing no-label monoatomic API retains exactly the native tape."""
    expected = _direct_outputs(GRAPHITE, tmp_path / "direct", "graphite", {"C"})
    processor = NcrystalProcessor()
    legacy = tmp_path / "legacy.endf"
    assert processor.generate_sab_tape(
        str(GRAPHITE), TEMPERATURE, "graphite", str(legacy),
    ) is None
    assert legacy.read_bytes() == expected["C"].read_bytes()
    _assert_selected(
        processor, GRAPHITE, "graphite", expected["C"], "C", 6000,
        tmp_path / "explicit.endf",
    )

@pytest.mark.integration
def test_pe_mixed_fallback_preserves_native_mf7(tmp_path, pe_reference_outputs):
    """Compare old mixed fallback to explicit scaled on intact amorphous PE."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        original = _direct_outputs(PE, tmp_path / "mixed", "reference", {"C", "H"})
    assert any("Mixed elastic mode" in str(w.message) for w in caught)
    for label in ("C", "H"):
        def mf7(path):
            return [line for line in path.read_bytes().splitlines()
                    if line[70:72] == b" 7"]

        assert mf7(original[label]) == mf7(pe_reference_outputs[label])
