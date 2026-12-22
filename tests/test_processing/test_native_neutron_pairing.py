"""Neutron-pairing regressions using synthetic ENDF metadata, not physics."""
from unittest.mock import Mock, patch

import pytest

from processing.core.config import AceGenerationConfig
from processing.validators import endf_validator


def _base(za):
    """Return a synthetic ground-state neutron evaluation header."""
    return {1: {451: {"ZA": za, "MAT": 125, "AWR": 1.0,
                      "NSUB": 10, "LIS": 0, "LISO": 0}}}


def _tsl(za, *, ns=0, natom=1):
    """Return synthetic natural-element TSL identity and ACE metadata."""
    identity = {"ZA": za, "AWR": 1.25}
    return {
        1: {451: dict(identity)},
        7: {4: dict(identity, MAT=7, B={3: 1.25, 6: natom}, NS=ns),
            2: dict(identity, LTHR=2)},
    }


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Provide concrete nonempty paths and controllable parser metadata."""
    base, tsl = tmp_path / "base.endf", tmp_path / "tsl.endf"
    base.write_text("synthetic neutron")
    tsl.write_text("synthetic thermal")
    mapping = {str(base): _base(1001), str(tsl): _tsl(1000)}
    parser = Mock()
    parser.parsefile.side_effect = mapping.__getitem__
    monkeypatch.setattr("processing.core.config._make_ace_endf_parser", lambda: parser)

    def infer(**options):
        return AceGenerationConfig.from_endf(
            base_endf_path=str(base), tsl_endf_files={"sample_000": str(tsl)},
            temperature=293.6, **options,
        )

    return base, tsl, mapping, parser, infer


@pytest.mark.parametrize("component,tsl_za,base_za", [("H", 1000, 1001), ("C", 6000, 6012)])
@pytest.mark.parametrize("explicit", [False, True])
def test_correct_native_pair(inputs, component, tsl_za, base_za, explicit):
    """Natural TSL ZA intentionally differs from the compatible neutron ZA."""
    base, tsl, mapping, _, infer = inputs
    mapping[str(base)] = _base(base_za)
    mapping[str(tsl)] = _tsl(tsl_za)
    cfg = infer(**({"expected_component": component} if explicit else {}))
    assert (cfg.base_za, cfg.za1, cfg.za2, cfg.za3) == (base_za, base_za, 0, 0)
    assert (cfg.natom, cfg.icoh, cfg.ielas, cfg.mti, cfg.mte) == (1, 1, 1, 237, 238)


@pytest.mark.parametrize("tsl_za,wrong_base", [
    (1000, 1002), (1000, 6012), (1000, 1000),
    (6000, 6013), (6000, 1001), (6000, 6000),
])
def test_wrong_neutron_isotope_or_element(inputs, tsl_za, wrong_base):
    """Element-only compatibility must not admit D, C-13 or unrelated data."""
    base, tsl, mapping, _, infer = inputs
    mapping[str(base)] = _base(wrong_base)
    mapping[str(tsl)] = _tsl(tsl_za)
    with pytest.raises(ValueError, match="Incompatible base neutron ZA"):
        infer()


def test_expected_component_cannot_be_substituted(inputs):
    """A fully valid H/base-H pair is not an explicitly requested C pair."""
    *_, infer = inputs
    with pytest.raises(ValueError, match="Inconsistent .*ZA/AWR"):
        infer(expected_component="C")
    with pytest.raises(ValueError, match="Unsupported selected"):
        infer(expected_component="O")


@pytest.mark.parametrize("section,field,value", [
    ((1, 451), "ZA", 6000),
    ((7, 4), "ZA", 6000),
    ((7, 2), "ZA", 6000),
    ((1, 451), "AWR", 1.5),
    ((7, 4), "AWR", float("nan")),
    ((7, 2), "AWR", None),
])
def test_inconsistent_principal_identity(inputs, section, field, value):
    """No authoritative principal ZA/AWR record may silently contradict another."""
    _, tsl, mapping, _, infer = inputs
    mf, mt = section
    mapping[str(tsl)][mf][mt][field] = value
    with pytest.raises(ValueError, match="Neutron pairing failed for sample_000"):
        infer()


def test_explicit_native_rejects_missing_header_and_wrong_principal_mass(inputs):
    """The native path requires MF1 and its principal B(3) mass-ratio identity."""
    _, tsl, mapping, _, infer = inputs
    del mapping[str(tsl)][1]
    with pytest.raises(ValueError, match="MF1/MT451"):
        infer(expected_component="H")
    mapping[str(tsl)] = _tsl(1000)
    mapping[str(tsl)][7][4]["B"][3] = 2.
    with pytest.raises(ValueError, match=r"B\(3\)"):
        infer(expected_component="H")


@pytest.mark.parametrize("ns,natom", [(1, 1), (0, 2)])
def test_explicit_native_rejects_unsupported_multiplicity(inputs, ns, natom):
    """An explicit native component cannot opt into mixed or multi-atom tapes."""
    _, tsl, mapping, _, infer = inputs
    mapping[str(tsl)] = _tsl(1000, ns=ns, natom=natom)
    with pytest.raises(ValueError, match="NS=0 and NATOM=1"):
        infer(expected_component="H", allow_additional_scatterers=True, mti=222)


@pytest.mark.parametrize("field,value", [("NSUB", 12), ("LIS", 1), ("LISO", 1), ("AWR", 0)])
def test_base_must_be_ground_state_neutron_evaluation(inputs, field, value):
    """ZA alone is not sufficient evidence for the appropriate base evaluation."""
    base, _, mapping, _, infer = inputs
    mapping[str(base)][1][451][field] = value
    with pytest.raises(ValueError, match="Neutron pairing failed"):
        infer()


def test_validated_receipt_preserves_pairing_and_avoids_decode(inputs, monkeypatch):
    """A workflow-local receipt must not erase the selected component identity."""
    base, tsl, mapping, parser, _ = inputs
    monkeypatch.setattr(endf_validator, "make_endf_parser", lambda: parser)
    monkeypatch.setattr(endf_validator, "_parser_policy", lambda parser: ("test",))
    validator = endf_validator.EndfValidator(retain_metadata=True)
    assert validator.validate_sab_tape(str(tsl), expected_za=1000)
    verified = validator.validated_path
    assert isinstance(verified, endf_validator.ValidatedTslPath)
    mapping[str(base)] = _base(1002)
    parser.reset_mock()
    with pytest.raises(ValueError, match="Incompatible base neutron ZA"):
        AceGenerationConfig.from_endf(
            base_endf_path=str(base), tsl_endf_files={"sample_000": verified},
            temperature=293.6, expected_component="H",
        )
    parser.parsefile.assert_called_once_with(str(base))


def test_every_sample_checked_before_dispatch(inputs):
    """A later mismatched component cannot be hidden behind a valid reference."""
    base, tsl, mapping, _, _ = inputs
    directory = tsl.parent / "thermal"
    directory.mkdir()
    first, second = directory / "reference.endf", directory / "second.endf"
    first.write_text("synthetic reference")
    second.write_text("another synthetic tape")
    mapping[str(first)] = mapping[str(tsl)]
    mapping[str(second)] = _tsl(6000)
    with patch("processing.pipelines.ace_pipeline.NjoyBatchOrchestrator") as batch:
        from processing.pipelines.ace_pipeline import UniversalAcePipeline

        pipeline = UniversalAcePipeline("njoy")
        with pytest.raises(ValueError, match="Neutron pairing failed for second"):
            pipeline.run_from_directory(
                base_endf_path=str(base), tsl_directory=str(directory),
                temperature=293.6, output_dir=str(tsl.parent / "ace"),
            )
        batch.return_value.process_ace_ensemble.assert_not_called()


def test_legacy_additional_scatterer_path_is_unchanged(inputs):
    """The explicit liquid/principal-only workflow remains outside this rule."""
    _, tsl, mapping, _, infer = inputs
    mapping[str(tsl)] = _tsl(1000, ns=1, natom=2)
    config = infer(allow_additional_scatterers=True, mti=222)
    assert config.natom == 2 and config.mti == 222


def test_legacy_isotope_specific_pair(inputs):
    """Do not reinterpret an isotope-specific legacy hydrogen law as natural."""
    base, tsl, mapping, _, infer = inputs
    mapping[str(tsl)] = _tsl(1001)
    assert infer().base_za == 1001
    mapping[str(base)] = _base(1002)
    with pytest.raises(ValueError, match="isotope-specific TSL requires ZA=1001"):
        infer()


def test_single_species_requires_za(inputs):
    """Missing principal ZA must not behave like an unrelated legacy material."""
    _, tsl, mapping, _, infer = inputs
    del mapping[str(tsl)][7][4]["ZA"]
    with pytest.raises(ValueError, match="Invalid MF7/MT4 ZA"):
        infer()


def test_native_inelastic_only_tape(inputs):
    """No elastic section leaves the legacy no-elastic deck unchanged."""
    _, tsl, mapping, _, infer = inputs
    del mapping[str(tsl)][7][2]
    cfg = infer(expected_component="H")
    assert (cfg.icoh, cfg.mte, cfg.ielas) == (0, 0, 0)
