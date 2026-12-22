"""Native solid component selection and failure-path regressions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import pytest

from processing.backends.ncrystal_processor import (
    NcrystalProcessor, UnsupportedLiquidAceExport,
)
from processing.validators.endf_validator import EndfValidator, ValidatedTslPath


def _atom(label, z, *, natural=True):
    return SimpleNamespace(
        elementName=lambda: label, Z=lambda: z, isNaturalElement=lambda: natural,
    )


class TestSolidComponentExport(TestCase):
    """Use deterministic native summaries and parsed identities, not glob order."""

    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.output = self.root / "selected.endf"
        self.composition = [(1 / 3, _atom("C", 6)), (2 / 3, _atom("H", 1))]
        self.records = [
            {"component": "C", "fraction": 1 / 3, "file": "material.endf"},
            {"component": "H", "fraction": 2 / 3, "file": "hydrogen.endf"},
        ]
        self.files = {"material.endf": "6000:6000", "hydrogen.endf": "1000:1000"}
        self.scratch = None

        def convert(**kwargs):
            self.scratch = Path(kwargs["outdir"])
            for name, value in self.files.items():
                path = self.scratch / name
                if value is None:
                    path.symlink_to(self.root / "external.endf")
                else:
                    path.write_text(value, encoding="utf-8")
            return {"files": self.records}

        def parsefile(path):
            mf1, mf7 = map(int, Path(path).read_text().split(":"))
            return {1: {451: {"ZA": mf1}}, 7: {4: {"ZA": mf7}}}

        self.converter = self.enterContext(patch(
            "processing.backends.ncrystal_processor.ncmat2endf.ncmat2endf",
            side_effect=convert,
        ))
        self.info = self.enterContext(patch(
            "processing.backends.ncrystal_processor.NC.createInfo",
            side_effect=lambda cfg: SimpleNamespace(composition=self.composition),
        ))
        self.enterContext(patch(
            "processing.backends.ncrystal_processor._resolve_solid_elastic_mode",
            return_value="mixed",
        ))
        self.parser = Mock()
        self.parser.parsefile.side_effect = parsefile
        self.enterContext(patch(
            "processing.validators.endf_validator.make_endf_parser", return_value=self.parser,
        ))

    def generate(self, label=None, *, source="virtual.ncmat", receipt=False):
        return NcrystalProcessor().generate_sab_tape(
            source, 296.0, "material", str(self.output),
            expected_atom_label=label, return_validated_path=receipt,
        )

    def assert_rejected(self, label="H"):
        with self.assertRaises(RuntimeError):
            self.generate(label)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.scratch.exists())

    def test_effective_mode_is_forwarded_and_recorded(self):
        with patch("processing.backends.ncrystal_processor._resolve_solid_elastic_mode",
                   return_value="scaled"):
            result = self.generate("C", receipt=True)
        self.assertEqual(self.converter.call_args.kwargs["elastic_mode"], "scaled")
        self.assertEqual(result.requested_elastic_mode, "mixed")
        self.assertEqual(result.effective_elastic_mode, "scaled")

    def test_selects_both_components_in_both_summary_orders(self):
        for reverse in (False, True):
            if reverse:
                self.records.reverse()
            for label, value in (("H", "1000:1000"), ("C", "6000:6000")):
                with self.subTest(reverse=reverse, label=label):
                    result = self.generate(label, receipt=True)
                    self.assertIsInstance(result, ValidatedTslPath)
                    self.assertEqual(result, str(self.output))
                    self.assertEqual(self.output.read_text(), value)
                    self.assertFalse(self.scratch.exists())
                    self.output.unlink()
        self.assertEqual(self.parser.parsefile.call_count, 4)

    def test_legacy_monoatomic_virtual_source_and_no_return(self):
        self.composition = [(1.0, _atom("C", 6))]
        self.records = [{"component": "C", "fraction": 1.0, "file": "material.endf"}]
        del self.files["hydrogen.endf"]
        self.assertIsNone(self.generate())
        self.assertEqual(self.output.read_text(), "6000:6000")
        self.converter.assert_called_once()
        self.info.assert_called_once_with("virtual.ncmat;temp=296.0K")

    def test_legacy_monoatomic_existing_source(self):
        self.composition = [(1.0, _atom("C", 6))]
        self.records = [{"component": "C", "fraction": 1.0, "file": "material.endf"}]
        del self.files["hydrogen.endf"]
        source = self.root / "solid.ncmat"
        source.write_text("NCMAT v7\n@DYNINFO\n", encoding="utf-8")
        self.assertIsNone(self.generate(source=str(source)))
        self.assertEqual(self.output.read_text(), "6000:6000")

    def test_missing_unknown_or_isotope_label_is_rejected(self):
        for label in (None, "D", "Fe"):
            with self.subTest(label=label):
                self.assert_rejected(label)

    def test_unsupported_native_isotope_and_duplicate_element(self):
        original = self.composition
        for atom in (_atom("H", 1, natural=False), _atom("C", 6)):
            with self.subTest(atom=atom):
                self.composition = [original[0], (2 / 3, atom)]
                self.assert_rejected()

    def test_invalid_component_records(self):
        original = self.records
        for records in (
            [],
            original[:1],
            original + [original[1].copy()],
            [original[0], dict(original[1], component="Fe")],
            [original[0], dict(original[1], fraction=0.5)],
            [original[0], dict(original[1], fraction=float("nan"))],
            [original[0], dict(original[1], file="material.endf")],
            [original[0], dict(original[1], file="../hydrogen.endf")],
            [original[0], dict(original[1], file=str(self.root / "external.endf"))],
            [original[0], dict(original[1], file="nested\\hydrogen.endf")],
            [original[0], dict(original[1], file="wrong.endf")],
            [original[0], {"component": "H", "file": "hydrogen.endf"}],
            [original[0], None],
        ):
            with self.subTest(records=records):
                self.records = records
                self.assert_rejected()
        self.parser.parsefile.assert_not_called()

    def test_missing_summary(self):
        original = self.converter.side_effect

        def no_summary(**kwargs):
            original(**kwargs)
            return None

        self.converter.side_effect = no_summary
        self.assert_rejected()

    def test_missing_empty_extra_and_symlink_outputs_are_rejected(self):
        original = self.files.copy()
        (self.root / "external.endf").write_text("1000:1000")
        for files in (
            {"material.endf": "6000:6000"},
            dict(original, **{"hydrogen.endf": ""}),
            dict(original, **{"hydrogen.endf": None}),
            dict(original, **{"orphan.endf": "1000:1000"}),
        ):
            with self.subTest(files=files):
                self.files = files
                self.assert_rejected()
        self.assertEqual((self.root / "external.endf").read_text(), "1000:1000")

    def test_valid_summary_cannot_mask_wrong_or_invalid_tape(self):
        for value in ("6000:6000", "1000:6000", "6000:1000", "not ENDF"):
            with self.subTest(value=value):
                self.files["hydrogen.endf"] = value
                self.assert_rejected()
        self.assertEqual(self.parser.parsefile.call_count, 4)

    def test_selected_tape_must_have_matching_optional_elastic_identity(self):
        self.parser.parsefile.side_effect = None
        self.parser.parsefile.return_value = {
            1: {451: {"ZA": 1000}},
            7: {4: {"ZA": 1000}, 2: {"ZA": 6000}},
        }
        self.assert_rejected()

    def test_occupied_destination_is_never_overwritten_or_removed(self):
        self.output.write_text("existing output")
        with self.assertRaisesRegex(RuntimeError, "destination already exists"):
            self.generate("H")
        self.assertEqual(self.output.read_text(), "existing output")
        self.converter.assert_not_called()

    def test_dangling_destination_symlink_is_preserved(self):
        external = self.root / "not-created.endf"
        self.output.symlink_to(external)
        with self.assertRaisesRegex(RuntimeError, "destination already exists"):
            self.generate("H")
        self.assertTrue(self.output.is_symlink())
        self.assertFalse(external.exists())
        self.converter.assert_not_called()

    def test_destination_created_during_conversion_is_preserved(self):
        convert = self.converter.side_effect

        def concurrent_destination(**kwargs):
            result = convert(**kwargs)
            self.output.write_text("independent output")
            return result

        self.converter.side_effect = concurrent_destination
        with self.assertRaises(RuntimeError):
            self.generate("H")
        self.assertEqual(self.output.read_text(), "independent output")
        self.assertFalse(self.scratch.exists())

    def test_copy_failure_removes_only_new_destination(self):
        def partial_copy(source, destination):
            destination.write(b"partial")
            raise OSError("copy failed")

        with patch("processing.backends.ncrystal_processor.shutil.copyfileobj",
                   side_effect=partial_copy):
            self.assert_rejected()

    def test_interrupted_copy_does_not_leave_partial_output(self):
        def partial_copy(source, destination):
            destination.write(b"partial")
            raise KeyboardInterrupt

        with patch("processing.backends.ncrystal_processor.shutil.copyfileobj",
                   side_effect=partial_copy), self.assertRaises(KeyboardInterrupt):
            self.generate("H")
        self.assertFalse(self.output.exists())
        self.assertFalse(self.scratch.exists())

    def test_unsafe_material_name_is_rejected_before_native_conversion(self):
        for name in ("../escape", "nested/file", "nested\\file"):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, "Unsafe ENDF material name"):
                NcrystalProcessor().generate_sab_tape(
                    "virtual.ncmat", 296.0, name, str(self.output), expected_atom_label="H",
                )
        self.converter.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_generic_validation_preserves_existing_mf7_only_contract(self):
        self.output.write_text("thermal tape")
        self.parser.parsefile.side_effect = None
        self.parser.parsefile.return_value = {7: {4: {}}}
        validator = EndfValidator()
        self.assertTrue(validator.validate_sab_tape(str(self.output)))
        self.assertFalse(validator.validate_sab_tape(str(self.output), expected_za=1000))


@patch("processing.backends.ncrystal_processor._resolve_solid_elastic_mode", return_value="mixed")
@patch("processing.backends.ncrystal_processor.ncmat2endf.ncmat2endf")
def test_legacy_mocked_converter_error_translation(mock_converter, mock_resolver, tmp_path):
    """Exceptions originating in the converter retain V1 RuntimeError form."""
    mock_converter.side_effect = ValueError("Simulated NCrystal physics error")
    with pytest.raises(RuntimeError, match="NCrystal ENDF generation failed: Simulated NCrystal physics error"):
        NcrystalProcessor().generate_sab_tape(
            ncmat_filepath="dummy.ncmat",
            material_name="dummy_mat",
            temperature=296.0,
            output_endf_path=str(tmp_path / "out.endf"),
        )
    mock_resolver.assert_called_once()
    mock_converter.assert_called_once()


@patch("processing.backends.ncrystal_processor.ncmat2endf.ncmat2endf")
def test_existing_plugin_liquid_is_not_sent_to_solid_converter(mock_converter, tmp_path):
    """A real liquid NCMAT must never lose its convolution during export."""
    material = tmp_path / "liquid.ncmat"
    material.write_text(
        "NCMAT v7\n@DYNINFO\n  element Xe\n  fraction 1\n"
        "  type freegas\n@CUSTOM_LIQUIDS\n"
        "  Xe incoherent 3 0.2 0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(UnsupportedLiquidAceExport):
        NcrystalProcessor().generate_sab_tape(
            ncmat_filepath=str(material),
            material_name="liquid",
            temperature=295.0,
            output_endf_path=str(tmp_path / "out.endf"),
        )
    mock_converter.assert_not_called()
    assert not (tmp_path / "out.endf").exists()


def test_solid_converter_refuses_liquid_plugin_fixture(tmp_path):
    source = Path(__file__).parents[1] / "fixtures" / "liquid_water_295K_illustrative.ncmat"
    with pytest.raises(UnsupportedLiquidAceExport):
        NcrystalProcessor(base_ncmat_file=str(source), temperature=295)
    with pytest.raises(UnsupportedLiquidAceExport):
        NcrystalProcessor().generate_sab_tape(str(source), 295, "bad", str(tmp_path / "bad.endf"))
    assert not (tmp_path / "bad.endf").exists()

@pytest.mark.parametrize("bragg,incoherent,expected", [
    (True, True, "mixed"), (False, True, "scaled"),
    (True, False, "greater"), (False, False, "greater"),
])
def test_resolve_mixed_elastic_modes(bragg, incoherent, expected):
    from processing.backends.ncrystal_processor import _resolve_solid_elastic_mode

    atom = SimpleNamespace(incoherentXS=lambda: .01, coherentXS=lambda: 5.)
    info = SimpleNamespace(
        composition=[(1., atom)], hasAtomInfo=lambda: bragg,
        hasHKLInfo=lambda: bragg, nHKL=lambda: 1 if bragg else 0,
    )
    components = (["coh_elas"] if bragg else []) + (["incoh_elas"] if incoherent else [])
    with patch("processing.backends.ncrystal_processor.NC.createInfo", return_value=info), \
         patch("NCrystal.misc.detect_scattering_components",
               return_value=components):
        assert _resolve_solid_elastic_mode("material.ncmat;temp=300K", "mixed") == expected


def test_resolve_disallows_unsafe_scaled_compound_fallback():
    from processing.backends.ncrystal_processor import _resolve_solid_elastic_mode

    atom = SimpleNamespace(incoherentXS=lambda: 0., coherentXS=lambda: 5.)
    info = SimpleNamespace(composition=[(.5, atom), (.5, atom)],
                           hasAtomInfo=lambda: False)
    with patch("processing.backends.ncrystal_processor.NC.createInfo", return_value=info), \
         patch("NCrystal.misc.detect_scattering_components",
               return_value=["incoh_elas"]):
        with pytest.raises(ValueError, match="would discard"):
            _resolve_solid_elastic_mode("material.ncmat;temp=300K", "mixed")


@pytest.mark.parametrize("mode", ["scaled", "greater"])
def test_explicit_mode_does_not_trigger_extra_native_loading(mode):
    from processing.backends.ncrystal_processor import _resolve_solid_elastic_mode
    with patch("processing.backends.ncrystal_processor.NC.createInfo") as info:
        assert _resolve_solid_elastic_mode("material.ncmat", mode) == mode
        info.assert_not_called()
