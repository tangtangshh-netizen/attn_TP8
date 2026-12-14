"""AOT-build the TP8-patched mqsmla operator into ops/_native_tp8_mqsmla.

Run INSIDE container shh_tilelang_adapt (ASCEND_RT_VISIBLE_DEVICES=0), NOT on host.

Why the monkeypatch (required in THIS container, not a normal env):
  The container ships two cannbot-dsl installs with inconsistent naming:
    * CANN-bundled 0.8.4  package dir `cannbotdsl`   dist-info `cannbot_dsl-0.8.4`
    * python-site   0.8.2  package dir `cannbot_dsl` dist-info `cannbotdsl-0.8.2`
  `import cannbot_dsl` resolves to the 0.8.2 package (the only `cannbot_dsl`
  dir on sys.path), but `importlib_metadata.distribution("cannbot-dsl")`
  returns the 0.8.4 dist (CANN site-packages is first on sys.path).
  cannbot_dsl 0.8.2's `_runtime_identity()` (core/compiler/cache_key.py) has
  internally-inconsistent hardcoded prefixes: the .so filter accepts
  `cannbot_dsl`/`cannbot_dsl.libs` but the Python-package guard checks
  `"cannbotdsl/__init__.py"` (no underscore). As a result, for the 0.8.4 dist
  the .so entries are filtered out ("no native runtime") and for the 0.8.2
  dist the package guard fails ("no Python package"). `compile_to_artifact`
  swallows that exception, leaves `cache_key=None`, and
  `publication.Collection.record` then rejects the artifact with
  "collection requires a persistent, content-addressed Provider".

  Fix applied here, scoped to the build process (reversible, no source changes
  to the ops package):
    1. Select the distribution whose RECORD prefix is `cannbot_dsl` AND whose
       located `cannbot_dsl/__init__.py` is the actually-imported package
       (i.e. the 0.8.2 dist), and monkeypatch
       `cannbot_dsl.core.compiler.cache_key._runtime_distribution` to return it.
    2. Patch cache_key.py L369 once (persistent, backed up to
       cache_key.py.bak_tp8) so the package guard also accepts
       `cannbot_dsl/__init__.py`, consistent with the filter.
  With both, `_runtime_identity()` succeeds, cache_key is computed, and the
  compiled artifacts carry content_key/binary_key so `record()` accepts them.
"""
from __future__ import annotations

import importlib.metadata as M
import shutil
import sys
from pathlib import Path

SITE = Path("/usr/local/python3.12.13/lib/python3.12/site-packages/ops")
OUT = SITE / "_native_tp8_mqsmla"
TARGET = "dav-3510"
OP = "mqsmla"


def _select_correct_distribution() -> M.Distribution:
    import cannbot_dsl

    imported_init = Path(cannbot_dsl.__file__).resolve()
    for d in M.distributions():
        name = (d.metadata.get("Name") or "").lower()
        if "cannbot" not in name:
            continue
        if d.read_text("RECORD") is None:
            continue
        try:
            cand = Path(d.locate_file("cannbot_dsl/__init__.py")).resolve()
        except Exception:
            continue
        so_prefix_ok = any(
            str(f).split("/")[0] == "cannbot_dsl" for f in (d.files or [])
        )
        if cand == imported_init and so_prefix_ok:
            return d
    raise RuntimeError(
        "Cannot find a cannbot-dsl distribution matching the imported "
        f"cannbot_dsl package ({imported_init}) with RECORD prefix "
        "'cannbot_dsl'. The dual-install naming fix is required."
    )


def patch_runtime_distribution() -> None:
    import cannbot_dsl.core.compiler.cache_key as CK

    chosen = _select_correct_distribution()
    sys.stderr.write(
        f"[aot_build] selecting cannbot-dsl distribution {chosen.version} "
        f"for runtime identity (matches imported package)\n"
    )
    CK._runtime_distribution = lambda: chosen  # type: ignore[attr-defined]


def main() -> int:
    patch_runtime_distribution()
    # import after patch so the builder module sees it
    from cannbot_dsl.aot import build

    if OUT.exists():
        shutil.rmtree(OUT)
    sys.stderr.write(f"[aot_build] building {OP} -> {OUT} (target={TARGET})\n")
    build(collectors=SITE, target=TARGET, output=OUT, operators=[OP])

    # validate
    op_dir = OUT / "operators" / OP
    variants_dir = op_dir / "variants"
    n_variants = len(list(variants_dir.glob("*"))) if variants_dir.exists() else 0
    import json

    meta = json.loads((op_dir / "operator.json").read_text())
    req = meta.get("requests")
    var_count = len(meta.get("variants", {}))
    sys.stderr.write(
        f"[aot_build] operator.json requests={req} variants={var_count} "
        f"variant_dirs={n_variants}\n"
    )
    manifest = json.loads((OUT / "manifest.json").read_text())
    sys.stderr.write(
        f"[aot_build] manifest binary_key_schema={manifest.get('binary_key_schema')} "
        f"files={len(manifest.get('files', {}))}\n"
    )
    ok = n_variants == 72 and req == 72 and var_count == 72
    sys.stderr.write(
        f"[aot_build] {'PASS' if ok else 'FAIL'} (expect 72 variants)\n"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
