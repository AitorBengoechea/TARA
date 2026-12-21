"""Neutron evaluation compatibility for selected native H and C solid tapes."""
from math import isfinite


# Explicit natural-element to dominant-isotope approximation for this campaign.
# Do not generalize to other elements, isotope mixtures or additional scatterers.
_NATIVE_PAIRS = {"H": (1000, 1001), "C": (6000, 6012)}


def _positive_number(raw, name):
    """Require a finite, positive numeric ENDF field.

    Parameters
    ----------
    raw : object
        Parsed scalar ENDF value.
    name : str
        Field name for diagnostics.

    Returns
    -------
    float
        Valid numerical value.

    Raises
    ------
    ValueError
        If the scalar is missing or invalid.
    """
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}: {raw!r}.") from exc
    if not isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {name}: {raw!r}.")
    return value


def _check_native_identity(tape, za, *, require_single_atom):
    """Check all native principal identity records without mass-based guessing.

    Parameters
    ----------
    tape : Mapping
        Parsed TSL evaluation.
    za : int
        Required natural elemental ZA.
    require_single_atom : bool
        Require the native selected-component NS=0, NATOM=1 convention.

    Raises
    ------
    ValueError
        If any required principal identity record disagrees.
    """
    inelastic = tape[7][4]
    header = tape.get(1, {}).get(451, {})
    sections = [("MF1/MT451", header), ("MF7/MT4", inelastic)]
    if 2 in tape[7]:
        sections.append(("MF7/MT2", tape[7][2]))
    awr = _positive_number(inelastic.get("AWR"), "MF7/MT4 AWR")
    for name, section in sections:
        if section.get("ZA") != za or _positive_number(section.get("AWR"), f"{name} AWR") != awr:
            raise ValueError(f"Inconsistent {name} ZA/AWR for native elemental ZA={za}.")
    if require_single_atom:
        if inelastic["NS"] != 0 or inelastic["B"][6] != 1:
            raise ValueError("Selected native solid requires NS=0 and NATOM=1.")
        if inelastic["B"][3] != awr:
            raise ValueError("Selected native solid MF7/MT4 B(3) disagrees with AWR.")


def _check_base_identity(header, neutron_za):
    """Require the approved ground-state incident-neutron evaluation.

    Parameters
    ----------
    header : Mapping
        Parsed base neutron MF1/MT451.
    neutron_za : int
        Required isotope ZA; H-1 or C-12.

    Raises
    ------
    ValueError
        If the neutron evaluation has a different identity.
    """
    if header.get("ZA") != neutron_za:
        raise ValueError(
            f"Incompatible base neutron ZA={header.get('ZA')!r}; "
            f"selected solid requires ZA={neutron_za}."
        )
    _positive_number(header.get("AWR"), "base neutron AWR")
    if header.get("NSUB") != 10 or header.get("LIS") != 0 or header.get("LISO") != 0:
        raise ValueError("Expected a ground-state incident-neutron evaluation (NSUB=10).")


def validate_native_solid_pairing(tape, base_header, *, expected_component=None):
    """Check H/C native solid pairing before inferring any NJOY processing deck.

    With no explicit component, the natural H/C, NS=0 tape identities
    trigger the compatibility rule, including the existing natural graphite
    case. Other legacy and explicit additional-scatterer models retain their
    previous handling. The explicit component selects the more restrictive
    native contract and prevents a valid tape of the wrong component passing.

    Parameters
    ----------
    tape : Mapping
        Parsed TSL evaluation or exact validated metadata receipt.
    base_header : Mapping
        Actual neutron MF1/MT451 metadata.
    expected_component : {"H", "C"} or None, optional
        Explicit selected native elemental component. No new isotope or
        general mixture support is inferred.

    Raises
    ------
    ValueError
        If the selected target, native identity or base evaluation is invalid
        or incompatible.

    Notes
    -----
    Natural H and C TSLs are paired with H-1 and C-12 respectively as an
    explicit dominant-isotope approximation. AWR is checked for structural
    consistency, not used as a tolerance-based test for isotope identity.
    This does not qualify the complete compound for transport.
    """
    inelastic = tape[7][4]
    if expected_component is not None:
        if expected_component not in _NATIVE_PAIRS:
            raise ValueError(f"Unsupported selected native solid component: {expected_component!r}.")
        za, neutron_za = _NATIVE_PAIRS[expected_component]
    else:
        if inelastic["NS"] != 0:
            return
        za = _positive_number(inelastic.get("ZA"), "MF7/MT4 ZA")
        if not za.is_integer():
            raise ValueError(f"Invalid MF7/MT4 ZA: {za!r}.")
        header_za = tape.get(1, {}).get(451, {}).get("ZA")
        pair = next((p for p in _NATIVE_PAIRS.values() if p[0] in (za, header_za)), None)
        if pair is None:
            # H/C isotope-specific legacy tapes are not natural-component
            # approximations. Retain the matching isotope, never substitute it.
            if int(za) // 1000 in (1, 6):
                if header_za is not None and header_za != za:
                    raise ValueError("Inconsistent legacy H/C MF1/MF7 ZA.")
                if base_header.get("ZA") != za:
                    raise ValueError(
                        f"Incompatible base neutron ZA={base_header.get('ZA')!r}; "
                        f"isotope-specific TSL requires ZA={int(za)}."
                    )
            return
        za, neutron_za = pair
    _check_native_identity(tape, za, require_single_atom=expected_component is not None)
    _check_base_identity(base_header, neutron_za)
