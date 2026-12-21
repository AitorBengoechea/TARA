"""Opt-in real NJOY qualification of selected PE-H/PE-C and graphite tapes."""
from hashlib import file_digest
import os
from pathlib import Path

from endf_parserpy import EndfParserPy
import numpy as np
import pytest

from core.data.input_pdos import PhononSpectra
from input_output.ncrystal.core import NCrystalFile
from processing.backends.ncrystal_processor import NcrystalProcessor
from processing.backends.njoy_executable import resolve_njoy_executable
from processing.backends.njoy_processor import NjoyProcessor
from processing.core.config import AceGenerationConfig
from processing.deck_builders.ace_builder import build_ace_deck
from processing.deck_builders.njoy_modules import build_moder_module
from processing.pipelines.ace_pipeline import UniversalAcePipeline
from processing.validators.endf_validator import ValidatedTslPath, make_endf_parser


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PE = FIXTURES / "ncrystal_tsl_HinCH2.ncmat"
GRAPHITE = FIXTURES / "C_sg194_pyrolytic_graphite.ncmat"
H1 = FIXTURES / "n_1-H-001g.jeff"
H2 = FIXTURES / "n_1-H-002g.jeff"
C12 = FIXTURES / "n_6-C-012g.jeff"
TEMPERATURE = 293.6


def _digest(path):
    """Return the SHA-256 digest of one actual input or output file."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _assert_thermal_xs(data, base_za, base_mat, reactions):
    """Check selected principal identity and finite real THERMR MF3 channels.

    Parameters
    ----------
    data : Mapping
        Parsed ASCII THERMR output.
    base_za, base_mat : int
        Expected neutron isotope and ENDF material identifiers.
    reactions : sequence of int
        Thermal inelastic and, when present, elastic MTs.
    """
    for mt in reactions:
        section = data[3][mt]
        assert section["ZA"] == base_za and section["MAT"] == base_mat
        grid = np.asarray(section["xstable"]["E"], dtype=float)
        xs = np.asarray(section["xstable"]["xs"], dtype=float)
        assert grid.ndim == 1 and grid.size > 1 and grid.shape == xs.shape
        assert np.isfinite(grid).all() and np.all(grid > 0) and np.all(np.diff(grid) >= 0)
        assert np.isfinite(xs).all() and np.all(xs >= 0) and np.any(xs > 0)


def _assert_ace_identity(ace, xsdir, za):
    """Check the NJOY type-1 thermal ACE moderator and XSDIR table identity.

    Parameters
    ----------
    ace, xsdir : pathlib.Path
        Newly generated thermal ACE and its index entry.
    za : int
        Expected moderator isotope.
    """
    lines = ace.read_text(encoding="ascii").splitlines()
    assert len(lines) > 12
    table = lines[0][:10].strip()
    assert table.endswith("t")
    # NJOY 2016 type-1 ACE: lines 3--6 hold sixteen (I7,F11.0) IZ/AW pairs.
    moderator_zas = [int(line[i:i+7]) for line in lines[2:6] for i in range(0, 72, 18)]
    assert moderator_zas[0] == za and not any(moderator_zas[1:])
    assert table in xsdir.read_text(encoding="ascii").split()


@pytest.mark.integration
@pytest.mark.parametrize("source,component,base,base_za,base_mat,wrong", [
    (PE, "H", H1, 1001, 125, (H2, C12)),
    (PE, "C", C12, 6012, 625, (H1,)),
    (GRAPHITE, "C", C12, 6012, 625, (H1,)),
], ids=["polyethylene-H", "polyethylene-C", "graphite"])
def test_real_selected_solid_thermr_and_ace(
    tmp_path, source, component, base, base_za, base_mat, wrong,
):
    """Compare inferred ACE execution with the direct explicit NJOY deck."""
    executable = os.environ.get("TARA_CAT00B_NJOY_EXEC")
    if not executable:
        pytest.skip("Set TARA_CAT00B_NJOY_EXEC for mandatory CAT-00b.2 qualification.")
    executable = resolve_njoy_executable(executable)
    for path in (source, base, *wrong):
        assert path.is_file() and path.stat().st_size > 0, f"Missing actual input: {path}"
    print(f"NJOY {executable} SHA256={_digest(executable)}")
    for path in (source, base, *wrong):
        print(f"Input {path.name} SHA256={_digest(path)}")

    tsl = tmp_path / "selected.endf"
    native = NcrystalProcessor(
        base_ncmat_file=str(source), temperature=TEMPERATURE, temp_dir=str(tmp_path),
    )
    # Exercise a genuine perturbed H realization, not only the reference.
    # This is the same diagnostic VDOS change used by CAT-00b.1.
    sampled = None
    try:
        if source == PE and component == "H":
            pdos = NCrystalFile.from_file(str(source)).pdos_for_atom(component)
            spectrum = PhononSpectra(pdos * (1.0 + 0.2 * np.linspace(0, 1, len(pdos))))
            sampled, label, _, _ = native.prepare_sample_material(1, spectrum, atom_label=component)
            assert label == component
            print(f"Perturbed NCMAT SHA256={_digest(Path(sampled))}")
        verified = native.generate_sab_tape(
            str(sampled or source), TEMPERATURE, "selected", str(tsl),
            expected_atom_label=component, return_validated_path=True,
        )
    finally:
        if sampled is not None:
            native.cleanup_analysis_file(sampled)
    assert isinstance(verified, ValidatedTslPath)
    tape = make_endf_parser().parsefile(str(tsl))
    za = 1000 if component == "H" else 6000
    assert tape[1][451]["ZA"] == tape[7][4]["ZA"] == za
    assert tape[7][4]["NS"] == 0 and tape[7][4]["B"][6] == 1
    lthr = tape[7][2]["LTHR"] if 2 in tape[7] else 0
    assert lthr in (0, 1, 2, 3)
    print(f"Selected tape ZA={za} LTHR={lthr} SHA256={_digest(tsl)}")

    for bad in wrong:
        for expected in (None, component):
            with pytest.raises(ValueError, match="Incompatible base neutron ZA"):
                AceGenerationConfig.from_endf(
                    base_endf_path=str(bad), tsl_endf_files={"selected": verified},
                    temperature=TEMPERATURE, expected_component=expected,
                )

    # Both automatic legacy inference and explicit selected-component inference
    # must produce the same unchanged controls for these valid tapes.
    options = dict(base_endf_path=str(base), tsl_endf_files={"selected": verified},
                   temperature=TEMPERATURE)
    config = AceGenerationConfig.from_endf(**options, expected_component=component)
    assert config == AceGenerationConfig.from_endf(**options)
    assert (config.base_za, config.base_mat, config.za1, config.natom) == (
        base_za, base_mat, base_za, 1,
    )
    output = tmp_path / "ace"
    pipeline = UniversalAcePipeline(str(executable), n_jobs=1)
    results = pipeline.run(
        sab_tapes={"selected": verified}, output_dir=str(output), config=config,
        save_xsdir=True, save_njoy_input=True,
    )
    assert set(results) == {"selected"}
    ace = Path(results["selected"])
    xsdir = output / "xsdir" / "selected.xsdir"
    _assert_ace_identity(ace, xsdir, base_za)

    # Reference card values come from the approved isotope and actual MF7
    # metadata, not the inferred configuration under test.
    direct_deck = build_ace_deck(
        base_endf_path=str(base), tsl_endf_path=str(tsl), base_za=base_za,
        base_mat=base_mat, tsl_mat=int(tape[7][4]["MAT"]), temp=TEMPERATURE,
        icoh=int(lthr != 0), natom=1, emax=5.0, suffix=".01",
        za1=base_za, za2=0, za3=0, elas_mat=238 if lthr else 0,
        ielas=lthr - 1 if lthr else 0, nbin=16, tol=.001, mti=237,
    )
    assert (output / "njoy_ace.inp").read_text() == direct_deck
    # Inspect the THERMR tape from a real direct run before ACER consumes it.
    head, tail = direct_deck.split("\nacer\n", 1)
    diagnostic_deck = head + "\n" + build_moder_module(-23, 26) + "acer\n" + tail
    processor = NjoyProcessor(str(executable), temp_dir=str(tmp_path))
    with processor.execute(
        diagnostic_deck, input_tapes={"tape20": str(base), "tape70": str(tsl)},
    ) as run:
        reactions = (237, 238) if lthr else (237,)
        # Match the existing NjoyRunner THERMR/PENDF decoding contract.
        # The strict compiled parser's selective decode can misidentify
        # the material from the tape identification record.
        data = EndfParserPy().parsefile(
            str(run.tape_path("tape26")), include=[3],
        )
        _assert_thermal_xs(data, base_za, base_mat, reactions)
        # Exact comparison of the native ACE numerical payload; the fixed
        # first two header records may contain run-date/title metadata.
        direct = run.tape_path("tape40").read_bytes().splitlines()
        assert ace.read_bytes().splitlines()[2:] == direct[2:]
        print("\n".join(run.stdout_text.splitlines()[:8]))
        print(f"THERMR SHA256={_digest(run.tape_path('tape26'))}; MTs={reactions}")
    print(f"ACE SHA256={_digest(ace)}; XSDIR SHA256={_digest(xsdir)}")
