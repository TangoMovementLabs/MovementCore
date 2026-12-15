"""Verify Rust dependency licenses and generate CycloneDX 1.5 SBOM and notices."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib
import uuid
from typing import Any

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "Unlicense",
        "Unicode-3.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "Zlib",
        "Apache-2.0 WITH LLVM-exception",
    }
)

_BOOL_OP_RE = re.compile(r"\s+(?:AND|OR)\s+")
_SBOM_UUID_NAMESPACE = uuid.UUID("6f9b389d-63c2-4ef2-9b18-921c44b5723c")


def _find_cargo_executable() -> str:
    found = shutil.which("cargo")
    if found is not None:
        return found
    candidate = pathlib.Path.home() / ".cargo" / "bin" / (
        "cargo.exe" if sys.platform == "win32" else "cargo"
    )
    if candidate.is_file():
        return str(candidate)
    raise FileNotFoundError("Unable to locate 'cargo' executable on PATH or in ~/.cargo/bin")


def extract_license_atoms(expression: str) -> list[str]:
    """Split an SPDX boolean expression into normalized leaf license identifiers."""
    stripped = expression.replace("(", " ").replace(")", " ")
    parts = [part.strip() for part in _BOOL_OP_RE.split(stripped) if part.strip()]
    return [" ".join(part.split()) for part in parts]


def validate_cargo_licenses(packages: list[dict[str, Any]], workspace_ids: set[str]) -> list[str]:
    """Return validation error messages for missing or non-allowlisted Cargo licenses."""
    errors: list[str] = []
    for pkg in sorted(packages, key=lambda item: (str(item["name"]), str(item["version"]))):
        pkg_id = str(pkg["id"])
        name = str(pkg["name"])
        version = str(pkg["version"])
        raw_license = pkg.get("license")
        if not isinstance(raw_license, str) or not raw_license.strip():
            errors.append(f"{name} {version} ({pkg_id}): missing SPDX license metadata")
            continue
        atoms = extract_license_atoms(raw_license)
        if not atoms:
            errors.append(f"{name} {version}: empty SPDX license expression {raw_license!r}")
            continue
        disallowed = [atom for atom in atoms if atom not in ALLOWED_LICENSES]
        if disallowed:
            kind = "workspace" if pkg_id in workspace_ids else "third-party"
            errors.append(
                f"{name} {version} ({kind}): unapproved license atom(s) {disallowed!r} "
                f"in {raw_license!r}"
            )
    return errors


def load_cargo_metadata(repo_root: pathlib.Path) -> dict[str, Any]:
    """Run ``cargo metadata --locked`` against ``Cargo.toml`` inside ``repo_root``."""
    cargo_bin = _find_cargo_executable()
    manifest_path = repo_root / "Cargo.toml"
    proc = subprocess.run(
        [
            cargo_bin,
            "metadata",
            "--manifest-path",
            str(manifest_path),
            "--format-version",
            "1",
            "--locked",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    data = json.loads(proc.stdout)
    if not isinstance(data, dict):
        msg = "Unexpected non-object output from cargo metadata"
        raise TypeError(msg)
    return data


def read_pyproject_info(repo_root: pathlib.Path) -> tuple[str, str, str]:
    """Return ``(name, version, license)`` declared in ``pyproject.toml``."""
    raw = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    project = raw["project"]
    return str(project["name"]), str(project["version"]), str(project["license"])


def render_third_party_notices(packages: list[dict[str, Any]], workspace_ids: set[str]) -> str:
    """Render deterministic Markdown license attributions for bundled Cargo dependencies."""
    third_party = [pkg for pkg in packages if str(pkg["id"]) not in workspace_ids]
    third_party.sort(key=lambda item: (str(item["name"]).lower(), str(item["version"])))
    lines = [
        "# Third-Party Rust Crate Licenses",
        "",
        "Binary distributions of `movement-core` (`movement_core._native`) statically link the",
        "following pure-Rust dependencies locked in `Cargo.lock`:",
        "",
        "| Crate | Version | SPDX License | Repository |",
        "|---|---|---|---|",
    ]
    for pkg in third_party:
        name = str(pkg["name"])
        version = str(pkg["version"])
        lic = str(pkg.get("license") or "UNKNOWN")
        repo = str(pkg.get("repository") or "—")
        lines.append(f"| `{name}` | `{version}` | `{lic}` | {repo} |")
    lines.append("")
    return "\n".join(lines)


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _cargo_component(pkg: dict[str, Any], scope: str) -> dict[str, Any]:
    name = str(pkg["name"])
    version = str(pkg["version"])
    lic = str(pkg.get("license") or "NOASSERTION")
    purl = f"pkg:cargo/{name}@{version}"
    component: dict[str, Any] = {
        "type": "library",
        "bom-ref": purl,
        "name": name,
        "version": version,
        "scope": scope,
        "purl": purl,
        "licenses": [{"expression": lic}],
    }
    repo = pkg.get("repository")
    if isinstance(repo, str) and repo.strip():
        component["externalReferences"] = [{"type": "vcs", "url": repo.strip()}]
    return component


def build_cyclonedx_sbom(
    *,
    pkg_name: str,
    pkg_version: str,
    pkg_license: str,
    packages: list[dict[str, Any]],
    workspace_ids: set[str],
    dist_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic CycloneDX 1.5 JSON SBOM covering Python, Rust, and dist files."""
    sorted_pkgs = sorted(packages, key=lambda item: (str(item["name"]).lower(), str(item["version"])))
    components: list[dict[str, Any]] = [
        _cargo_component(pkg, scope="required") for pkg in sorted_pkgs
    ]

    dist_entries: list[str] = []
    if dist_dir is not None and dist_dir.is_dir():
        artifacts = sorted(
            [*dist_dir.glob("*.whl"), *dist_dir.glob("*.tar.gz")],
            key=lambda p: p.name,
        )
        for artifact in artifacts:
            sha256_hex = _sha256_file(artifact)
            dist_entries.append(f"{artifact.name}:{sha256_hex}")
            components.append(
                {
                    "type": "file",
                    "bom-ref": f"dist:{artifact.name}",
                    "name": artifact.name,
                    "version": pkg_version,
                    "hashes": [{"alg": "SHA-256", "content": sha256_hex.lower()}],
                    "licenses": [{"expression": pkg_license}],
                }
            )

    fingerprint_seed = "|".join(
        [
            pkg_name,
            pkg_version,
            *(f"{p['name']}@{p['version']}" for p in sorted_pkgs),
            *dist_entries,
        ]
    )
    serial = uuid.uuid5(_SBOM_UUID_NAMESPACE, fingerprint_seed)

    root_purl = f"pkg:pypi/{pkg_name}@{pkg_version}"
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "component": {
                "type": "library",
                "bom-ref": root_purl,
                "name": pkg_name,
                "version": pkg_version,
                "purl": root_purl,
                "licenses": [{"expression": pkg_license}],
            },
            "tools": {
                "components": [
                    {
                        "type": "application",
                        "name": "movement-core-generate-sbom",
                        "version": pkg_version,
                    }
                ]
            },
        },
        "components": components,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Cargo dependency licenses and generate CycloneDX 1.5 SBOM/notices."
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Path to MovementCore repository root.",
    )
    parser.add_argument(
        "--check-licenses",
        action="store_true",
        help="Fail non-zero if any workspace or Cargo dependency uses a non-allowlisted license.",
    )
    parser.add_argument(
        "--sbom-out",
        type=pathlib.Path,
        default=None,
        help="Optional output path for CycloneDX 1.5 JSON SBOM.",
    )
    parser.add_argument(
        "--notices-out",
        type=pathlib.Path,
        default=None,
        help="Optional output path for THIRD_PARTY_LICENSES.md.",
    )
    parser.add_argument(
        "--dist-dir",
        type=pathlib.Path,
        default=None,
        help="Optional directory containing built *.whl and *.tar.gz artifacts to hash into SBOM.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    pkg_name, pkg_version, pkg_license = read_pyproject_info(repo_root)
    metadata = load_cargo_metadata(repo_root)
    packages_raw = metadata.get("packages", [])
    workspace_raw = metadata.get("workspace_members", [])
    if not isinstance(packages_raw, list) or not isinstance(workspace_raw, list):
        msg = "Malformed cargo metadata payload"
        raise TypeError(msg)
    packages: list[dict[str, Any]] = [p for p in packages_raw if isinstance(p, dict)]
    workspace_ids: set[str] = {str(w) for w in workspace_raw}

    if args.check_licenses:
        errors = validate_cargo_licenses(packages, workspace_ids)
        if pkg_license not in ALLOWED_LICENSES:
            errors.append(f"pyproject.toml license {pkg_license!r} is not in allowlist")
        if errors:
            for err in errors:
                print(f"LICENSE CHECK FAILED: {err}", file=sys.stderr)
            return 1
        print(f"Verified permissive SPDX licenses across {len(packages)} Cargo package(s).")

    if args.notices_out is not None:
        notices_text = render_third_party_notices(packages, workspace_ids)
        args.notices_out.parent.mkdir(parents=True, exist_ok=True)
        with args.notices_out.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(notices_text)
        print(f"Wrote third-party notices to {args.notices_out}")

    if args.sbom_out is not None:
        sbom = build_cyclonedx_sbom(
            pkg_name=pkg_name,
            pkg_version=pkg_version,
            pkg_license=pkg_license,
            packages=packages,
            workspace_ids=workspace_ids,
            dist_dir=args.dist_dir.resolve() if args.dist_dir is not None else None,
        )
        args.sbom_out.parent.mkdir(parents=True, exist_ok=True)
        with args.sbom_out.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(sbom, indent=2) + "\n")
        print(f"Wrote CycloneDX 1.5 SBOM ({len(sbom['components'])} components) to {args.sbom_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
