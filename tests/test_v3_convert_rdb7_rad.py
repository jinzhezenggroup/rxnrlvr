"""Unit tests for scripts/archive/v3/v3_0_convert_rdb7_rad.py (streaming R-only RDB7-Rad converter)."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.archive

from rxnrlvr.data import (
    FORBIDDEN_SINGLE_ENDED_NPZ_KEYS,
    audit_single_ended_npz,
    load_records_npz,
)
from rxnrlvr.geometry import center_coords

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_converter_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "archive" / "v3" / "v3_0_convert_rdb7_rad.py"
    spec = importlib.util.spec_from_file_location("v3_0_convert_rdb7_rad", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _format_qchem_log(
    atoms: list[tuple[str, float, float, float]],
    *,
    init_atoms: list[tuple[str, float, float, float]] | None = None,
    state_line: str | None = "0 2",
    second_state_line: str | None = "0 2",
    include_read_block: bool = True,
    converged: bool = True,
    include_coord_block: bool = True,
    include_post_sno: bool = True,
    sno_atoms: list[tuple[str, float, float, float]] | None = None,
    include_pre_sno: bool = False,
) -> str:
    lines = ["Welcome to Q-Chem", "User input:", "--------------------------------------------------------------"]
    if state_line is not None:
        lines.append("$molecule")
        lines.append(state_line)
        for sym, x, y, z in (init_atoms or atoms):
            lines.append(f"{sym}  {x:14.10f}  {y:14.10f}  {z:14.10f}")
        lines.append("$end")
    if include_pre_sno:
        lines.extend(
            [
                "             Standard Nuclear Orientation (Angstroms)",
                "    I     Atom           X                Y                Z",
                " ----------------------------------------------------------------",
            ]
        )
        for i, (sym, x, y, z) in enumerate(init_atoms or atoms, start=1):
            lines.append(f"   {i:2d}     {sym:2s}   {x:14.10f}   {y:14.10f}   {z:14.10f}")
    if converged:
        lines.append("  **  OPTIMIZATION CONVERGED  **")
        lines.append("  ******************************")
        lines.append("")
    if include_coord_block:
        lines.append("                       Coordinates (Angstroms)")
        lines.append("     ATOM                X               Y               Z")
        for i, (sym, x, y, z) in enumerate(atoms, start=1):
            lines.append(f"     {i:2d}  {sym:2s}       {x:14.10f}  {y:14.10f}  {z:14.10f}")
        lines.append("")
    if second_state_line is not None:
        lines.extend(["$molecule", second_state_line, "C", "$end"])
    if include_read_block:
        lines.extend(["$molecule", "read", "$end"])
    if include_post_sno:
        lines.extend(
            [
                "             Standard Nuclear Orientation (Angstroms)",
                "    I     Atom           X                Y                Z",
                " ----------------------------------------------------------------",
            ]
        )
        for i, (sym, x, y, z) in enumerate(sno_atoms or atoms, start=1):
            lines.append(f"   {i:2d}     {sym:2s}   {x:14.10f}   {y:14.10f}   {z:14.10f}")
        lines.append(" ----------------------------------------------------------------")
    return "\n".join(lines) + "\n"


def _write_tar_gz(tar_path: Path, members: dict[str, bytes]) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))


def _write_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    cols = ["idx", "rsmi", "psmi", "rinchi", "pinchi", "dE0", "dH0", "RMG_family"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_parse_qchem_reactant_log_valid_and_fail_closed() -> None:
    mod = _load_converter_module()
    init = [("C", 0.0, 0.0, 0.0), ("C", 1.70, 0.0, 0.0), ("N", 3.20, 0.0, 0.0)]
    conv = [("C", 0.0, 0.0, 0.0), ("C", 1.45, 0.0, 0.0), ("N", 2.85, 0.0, 0.0)]
    # Rigidly rotated+translated SNO (same pairwise distances -> accepted)
    sno_rot = [("C", 2.0, 0.0, -1.0), ("C", 2.0, 1.45, -1.0), ("N", 2.0, 2.85, -1.0)]

    z, x, q, uhf = mod.parse_qchem_reactant_log(
        _format_qchem_log(conv, init_atoms=init, sno_atoms=sno_rot)
    )
    assert z.tolist() == [6, 6, 7]
    assert q == 0.0 and uhf == 1
    assert np.allclose(x, np.array([[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.85, 0.0, 0.0]]))

    # Fallback to post-convergence SNO when Coordinates block absent
    z_fb, x_fb, _, _ = mod.parse_qchem_reactant_log(
        _format_qchem_log(conv, include_coord_block=False, include_post_sno=True)
    )
    assert z_fb.tolist() == [6, 6, 7] and np.allclose(x_fb, x)

    # Reject pre-convergence-only SNO when Coordinates block absent
    with pytest.raises(ValueError, match="no converged"):
        mod.parse_qchem_reactant_log(
            _format_qchem_log(conv, include_coord_block=False, include_post_sno=False, include_pre_sno=True)
        )

    # Reject distorted post-convergence SNO mismatch
    sno_bad = [("C", 0.0, 0.0, 0.0), ("C", 1.60, 0.0, 0.0), ("N", 2.85, 0.0, 0.0)]
    with pytest.raises(ValueError, match="differs from Coordinates"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, sno_atoms=sno_bad))

    # Reject missing $molecule, read-before-state, malformed state, inconsistent states, non-(0,2), unconverged
    with pytest.raises(ValueError, match="no explicit"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, state_line=None, second_state_line=None, include_read_block=False))
    with pytest.raises(ValueError, match="before any explicit state"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, state_line=None, second_state_line=None, include_read_block=True))
    with pytest.raises(ValueError, match="malformed"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, state_line="charge = 0"))
    with pytest.raises(ValueError, match="inconsistent"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, state_line="0 2", second_state_line="-1 2"))
    with pytest.raises(ValueError, match="unexpected electronic state"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, state_line="0 1", second_state_line="0 1"))
    with pytest.raises(ValueError, match="OPTIMIZATION CONVERGED"):
        mod.parse_qchem_reactant_log(_format_qchem_log(conv, converged=False))

    # --allow-other-states permits explicit (-1, 3) -> uhf=2 (C2N: sum(Z)=19, 19-(-1)=20 even, uhf=2 even)
    _, _, q_alt, uhf_alt = mod.parse_qchem_reactant_log(
        _format_qchem_log(conv, state_line="-1 3", second_state_line="-1 3"),
        allow_other_states=True,
    )
    assert q_alt == -1.0 and uhf_alt == 2

    # Electron-spin parity mismatch fails closed (CO: sum(Z)=14 even, charge=0, mult=2 -> uhf=1 odd)
    co = [("C", 0.0, 0.0, 0.0), ("O", 1.13, 0.0, 0.0)]
    with pytest.raises(ValueError, match="parity mismatch"):
        mod.parse_qchem_reactant_log(_format_qchem_log(co, state_line="0 2", second_state_line="0 2"))

    # Malformed pre-convergence SNO block is ignored when post-convergence Coordinates block is valid
    malformed_pre = (
        "$molecule\n0 2\nC 0 0 0\nF 1.35 0 0\n$end\n"
        "Standard Nuclear Orientation (Angstroms)\n   GARBAGE_NOT_A_TABLE\n"
        "  **  OPTIMIZATION CONVERGED  **\n"
        "  Coordinates (Angstroms)\n     ATOM X Y Z\n"
        "     1  C  0.0 0.0 0.0\n     2  F  1.35 0.0 0.0\n"
    )
    z_ok, _, _, _ = mod.parse_qchem_reactant_log(malformed_pre)
    assert z_ok.tolist() == [6, 9]


def test_convert_rdb7_rad_end_to_end_streaming_dedup_and_firewall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_converter_module()
    assert mod._safe_git_sha(tmp_path) == "unknown"

    ccn_init = [("C", 0.0, 0.0, 0.0), ("C", 1.80, 0.0, 0.0), ("N", 3.30, 0.0, 0.0)]
    ccn_conv = [("C", 0.0, 0.0, 0.0), ("C", 1.45, 0.0, 0.0), ("N", 2.85, 0.0, 0.0)]
    cnc_conv = [("C", 0.0, 0.0, 0.0), ("N", 1.40, 0.0, 0.0), ("C", 2.80, 0.0, 0.0)]
    cf_conv = [("C", 0.0, 0.0, 0.0), ("F", 1.35, 0.0, 0.0)]

    # C2N has 2 rinchi isomers; Non_RMG_Family has lowest dE0 (5.0) and MUST be skipped;
    # lowest NAMED dE0 across formula C2N is 12.0 (intra_H_migration, on idx=7), so BOTH C2N parents get it.
    # For rinchi A (idx 10 and 3), lowest idx=3 MUST be picked as representative log.
    # CF has a dE0 tie (15.0) at idx=20 and idx=21 -> deterministic tie-break by lowest idx=20 (Ketoenol).
    rows = [
        {
            "idx": "10",
            "rsmi": "[C:1]=[C:2]=[N:3]",
            "psmi": "POISON_PSMI_10",
            "rinchi": "InChI=1S/C2N/c1-2-3",
            "pinchi": "POISON_PINCHI_10",
            "dE0": "5.0",
            "dH0": "-1.0",
            "RMG_family": "Non_RMG_Family",
        },
        {
            "idx": "3",
            "rsmi": "[C:1]=[C:2]=[N:3]",
            "psmi": "POISON_PSMI_3",
            "rinchi": "InChI=1S/C2N/c1-2-3",
            "pinchi": "POISON_PINCHI_3",
            "dE0": "20.0",
            "dH0": "2.0",
            "RMG_family": "Intra_R_Add_Exocyclic",
        },
        {
            "idx": "7",
            "rsmi": "[C:1]=[N:2]=[C:3]",
            "psmi": "POISON_PSMI_7",
            "rinchi": "InChI=1S/C2N/c1-3-2",
            "pinchi": "POISON_PINCHI_7",
            "dE0": "12.0",
            "dH0": "0.5",
            "RMG_family": "intra_H_migration",
        },
        {
            "idx": "20",
            "rsmi": "[C:1][F:2]",
            "psmi": "POISON_PSMI_20",
            "rinchi": "InChI=1S/CF/c1-2",
            "pinchi": "POISON_PINCHI_20",
            "dE0": "15.0",
            "dH0": "0.0",
            "RMG_family": "Ketoenol",
        },
        {
            "idx": "21",
            "rsmi": "[C:1][F:2]",
            "psmi": "POISON_PSMI_21",
            "rinchi": "InChI=1S/CF/c1-2",
            "pinchi": "POISON_PINCHI_21",
            "dE0": "15.0",
            "dH0": "0.0",
            "RMG_family": "R_Addition_COm",
        },
    ]
    csv_p = tmp_path / "wb97xd3_rad.csv"
    tar_p = tmp_path / "wb97xd3_rad.tar.gz"
    _write_csv(csv_p, rows)

    poison = b"\xff\xfe\x00INVALID_UTF8_SHOULD_NEVER_BE_OPENED"
    members = {
        "wb97xd3_rad/rxn000003/r000003.log": _format_qchem_log(ccn_conv, init_atoms=ccn_init).encode("utf-8"),
        "wb97xd3_rad/rxn000003/ts000003.log": poison,
        "wb97xd3_rad/rxn000003/p000003.log": poison,
        "wb97xd3_rad/rxn000007/r000007.log": _format_qchem_log(cnc_conv).encode("utf-8"),
        "wb97xd3_rad/rxn000007/ts000007.log": poison,
        "wb97xd3_rad/rxn000007/p000007_0.log": poison,
        # Non-representative idx=10 and idx=21 are also poisoned to prove only lowest-idx logs are opened
        "wb97xd3_rad/rxn000010/r000010.log": poison,
        "wb97xd3_rad/rxn000020/r000020.log": _format_qchem_log(cf_conv).encode("utf-8"),
        "wb97xd3_rad/rxn000021/r000021.log": poison,
    }
    _write_tar_gz(tar_p, members)

    # Provenance JSON
    prov_p = tmp_path / "provenance.json"
    prov_p.write_text(
        json.dumps(
            {
                "files": {
                    "wb97xd3_rad.csv": {
                        "sha256": hashlib.sha256(csv_p.read_bytes()).hexdigest(),
                        "md5": hashlib.md5(csv_p.read_bytes()).hexdigest(),
                    },
                    "wb97xd3_rad.tar.gz": {
                        "sha256": hashlib.sha256(tar_p.read_bytes()).hexdigest(),
                        "md5": hashlib.md5(tar_p.read_bytes()).hexdigest(),
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    # Spy on TarFile.extractfile to verify ONLY lowest-idx reactant logs are ever opened
    opened: list[str] = []
    orig_extract = tarfile.TarFile.extractfile

    def _spy_extract(self: tarfile.TarFile, member: Any) -> Any:
        name = member.name if hasattr(member, "name") else str(member)
        opened.append(name)
        assert re.fullmatch(r"r\d{6}\.log", Path(name).name), f"Opened non-reactant log: {name}"
        return orig_extract(self, member)

    monkeypatch.setattr(tarfile.TarFile, "extractfile", _spy_extract)

    out_npz = tmp_path / "rdb7_rad.npz"
    out_sum = tmp_path / "rdb7_rad.summary.json"
    rc = mod.main(
        [
            "--csv", str(csv_p),
            "--tar", str(tar_p),
            "--out-npz", str(out_npz),
            "--out-summary", str(out_sum),
            "--provenance-json", str(prov_p),
        ]
    )
    assert rc == 0
    assert sorted(opened) == [
        "wb97xd3_rad/rxn000003/r000003.log",
        "wb97xd3_rad/rxn000007/r000007.log",
        "wb97xd3_rad/rxn000020/r000020.log",
    ]

    with np.load(out_npz, allow_pickle=True) as d:
        assert set(d.files).isdisjoint(FORBIDDEN_SINGLE_ENDED_NPZ_KEYS)
        for k in d.files:
            if d[k].dtype == object:
                joined = " ".join(str(v) for v in d[k].ravel())
                assert "POISON_PSMI" not in joined
                assert "POISON_PINCHI" not in joined

    fw = audit_single_ended_npz(out_npz, forbid_target_keys=True, require_unimolecular=True, require_open_shell=True)
    assert fw["firewall_pass"] is True

    recs = load_records_npz(out_npz, require_single_ended=True)
    assert [r.reaction_id for r in recs] == ["rdb7_rad_000003", "rdb7_rad_000007", "rdb7_rad_000020"]
    assert all(r.dataset == "rdb7_rad" and r.charge == 0.0 and r.uhf == 1 for r in recs)
    assert recs[0].reaction_family == "rdb7_rad:intra_h_migration"
    assert recs[1].reaction_family == "rdb7_rad:intra_h_migration"
    assert recs[2].reaction_family == "rdb7_rad:ketoenol"
    # Converged coords (centered), NOT initial coords
    expected_ccn = center_coords(np.array([[0.0, 0.0, 0.0], [1.45, 0.0, 0.0], [2.85, 0.0, 0.0]]))
    assert np.allclose(recs[0].r_coords_ang, expected_ccn, atol=1e-5)

    summary = json.loads(out_sum.read_text(encoding="utf-8"))
    assert summary["config"]["family_scheme"] == "per_formula_lowest_dE0_named_rmg_family"
    assert summary["stats"]["n_unique_parents_exported"] == 3
    assert summary["stats"]["n_ts_or_p_logs_opened"] == 0
    assert summary["source"]["provenance_verification"]["verified"] is True

    # Determinism check + --out-extra-prov-json wrapper
    out_npz2 = tmp_path / "rdb7_rad_2.npz"
    out_ep = tmp_path / "rdb7_rad.extra_prov.json"
    rc2 = mod.main(
        [
            "--csv", str(csv_p),
            "--tar", str(tar_p),
            "--out-npz", str(out_npz2),
            "--out-extra-prov-json", str(out_ep),
        ]
    )
    assert rc2 == 0
    assert hashlib.sha256(out_npz.read_bytes()).hexdigest() == hashlib.sha256(out_npz2.read_bytes()).hexdigest()
    ep = json.loads(out_ep.read_text(encoding="utf-8"))
    assert "rdb7_rad" in ep and ep["rdb7_rad"]["family_scheme"] == "per_formula_lowest_dE0_named_rmg_family"


def test_convert_rdb7_rad_rejects_bad_inputs_and_is_torch_free(tmp_path: Path) -> None:
    mod = _load_converter_module()
    cf_conv = [("C", 0.0, 0.0, 0.0), ("F", 1.35, 0.0, 0.0)]
    cf_disc = [("C", 0.0, 0.0, 0.0), ("F", 10.0, 0.0, 0.0)]

    def _run_case(name: str, rows: list[dict[str, Any]], log_atoms: list[tuple[str, float, float, float]] | None, prov: dict[str, Any] | None = None) -> None:
        sub = tmp_path / name
        csv_p = sub / "wb97xd3_rad.csv"
        tar_p = sub / "wb97xd3_rad.tar.gz"
        _write_csv(csv_p, rows)
        members = {}
        if log_atoms is not None:
            members["wb97xd3_rad/rxn000001/r000001.log"] = _format_qchem_log(log_atoms).encode("utf-8")
        _write_tar_gz(tar_p, members)
        argv = ["--csv", str(csv_p), "--tar", str(tar_p), "--out-npz", str(sub / "out.npz")]
        if prov is not None:
            pp = sub / "prov.json"
            pp.write_text(json.dumps(prov), encoding="utf-8")
            argv.extend(["--provenance-json", str(pp)])
        mod.main(argv)

    base_row = {
        "idx": "1",
        "rsmi": "[C:1][F:2]",
        "psmi": "P",
        "rinchi": "InChI=1S/CF/c1-2",
        "pinchi": "InChI=1S/CF/c1-2",
        "dE0": "10.0",
        "dH0": "0.0",
        "RMG_family": "Ketoenol",
    }

    with pytest.raises(ValueError, match="bimolecular"):
        _run_case("bimol_smi", [{**base_row, "rsmi": "[C:1].[F:2]"}], cf_conv)
    with pytest.raises(ValueError, match="non-unimolecular"):
        _run_case("disc_geom", [base_row], cf_disc)
    with pytest.raises(ValueError, match="no named"):
        _run_case("no_named", [{**base_row, "RMG_family": "Non_RMG_Family"}], cf_conv)
    with pytest.raises(ValueError, match="formula"):
        _run_case("form_mismatch", [{**base_row, "rinchi": "InChI=1S/CN/c1-2"}], cf_conv)
    with pytest.raises(FileNotFoundError, match="Missing"):
        _run_case("missing_log", [base_row], None)
    with pytest.raises(ValueError, match="Checksum mismatch"):
        _run_case(
            "bad_sha",
            [base_row],
            cf_conv,
            prov={"files": {"wb97xd3_rad.csv": {"sha256": "0" * 64}, "wb97xd3_rad.tar.gz": {"sha256": "0" * 64}}},
        )
    with pytest.raises(ValueError, match="No expected sha256/md5"):
        _run_case("empty_prov", [base_row], cf_conv, prov={"files": {}})

    # Torch-free subprocess import guard
    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    code = (
        "import importlib.util, sys\n"
        "sys.modules['torch'] = None\n"
        "spec = importlib.util.spec_from_file_location('c', "
        f"{str(REPO_ROOT / 'scripts' / 'archive' / 'v3' / 'v3_0_convert_rdb7_rad.py')!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "print('TORCH_FREE_CONV_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "TORCH_FREE_CONV_OK" in proc.stdout
