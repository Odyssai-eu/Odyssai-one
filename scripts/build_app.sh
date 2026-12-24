#!/usr/bin/env bash
# Assemble dist/Odyssai-one.app: Swift app, two embedded Python environments, engine, all signed.
#
#   scripts/build_app.sh [--dry-run] [--skip-mlxvlm] [--out <folder>]
#
#   --dry-run       prints the fourteen steps, runs nothing, touches neither dist/ nor .build-number
#   --skip-mlxvlm   does not embed the second Python (mlx-vlm, decision mode): development build
#   --out <folder>  output (default: dist/ at the repo root; a relative path starts from the root)
#
# Variable: CODESIGN_IDENTITY (default: Sophie's Developer ID identity). Missing from the keychain, the
# signature falls back to ad hoc (-) with a warning.
#
# Each real run increments .build-number: the build number is never hardcoded.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_IDENTITY="Developer ID Application: Dupont Sophie (U2YXX868N2)"
IDENTITY="${CODESIGN_IDENTITY:-$DEFAULT_IDENTITY}"
# Second Python (python-mlxvlm): general service environment, it carries mlx-lm, mlx-vlm, mlx-audio
# and mlx-embeddings (decision, drafters via mlx_vlm.server, audio, embeddings). The first three pins
# are identical to MLXVLM_PINS in scripts/decision/install-decision.sh (OdyssAI-X): change them
# together, never alone. mlx-lm and mlx-audio are the versions uv resolves with them (measured 2026-11-29).
# mlx-vlm is pinned to a commit: no published version has both `inkling2` (Inkling 2 mini) and
# `qwen4_moe` (Qwen4-35B-A3B). f7fcdbe3 (Neywa-Labs/mlx-vlm, ex-Blaizzy, main of 2026-12-04) carries
# both; mlx 0.32.5, transformers 5.26.0 and mlx-audio 0.6.9 are the versions of the venv validated with it
# (mlxconvert f973966, overlays/mlx_vlm-qwen4/requirements.lock).
# scripts/patches/mlx-vlm-qwen4.patch is applied on this commit after install: upstream PRs #2899 and #2900
# (still draft) and the PLE store has one map per file, without which Qwen4-35B-A3B-Q6h16-ng8 does not
# load (EMFILE). It goes away when upstream has merged all three: change the commit and remove the patch.
# scripts/patches/mlx-vlm-deepseekocr.patch gives DeepseekOCRProcessor its own from_pretrained: without
# it, AutoTokenizer follows the checkpoint's auto_map to its PyTorch code (torch, addict...) and DeepSeek-OCR
# does not load. Unlimited-OCR, which inherits from it, already had its own.
# scripts/patches/mlx-vlm-lfm3-dspark.patch opens LFM3 to DSpark/DFlash drafters: the model exposes its
# hidden states to the requested layers, its short convolution goes through `update_window` (draft
# rejection is cancelled by the shared cache transaction) and it declares `rollback_speculative_cache`.
# Without a drafter, the output is identical to upstream (measured 2026-12-08, 4 prompts, greedy).
# scripts/patches/mlx-vlm-nanbeige.patch brings Nanbeige4.3 (looped transformer, model_type `nanbeige`)
# to mlx-vlm, absent upstream, for its DFlash2 drafter: the layer stack runs `num_loops` times, the
# drafter targets the unrolled stack (index loop * layers + layer, layer output) and the model declares
# its unrolled depth (`target_layer_count`), which the compatibility test reads before counting the
# physical layers; it also adds `dflash2` to the drafter kind table, without which the runner
# rejects it as "not a drafter". Finally `nanbeige` joins the models whose template already carries the
# BOS (should_add_special_tokens): otherwise the prompt starts with two BOS and the answer changes (17 x 23:
# 401 instead of 391, model logits identical to mlx-lm to within 0.0). Measured 2026-12-10 (Q8h16, 3 prompts): 51% of proposed tokens accepted, 2.1 tokens
# per pass; when reading the layer input, 30%.
# All scripts/patches/mlx-vlm-*.patch are applied, in alphabetical order.
# mlx-embeddings is pinned to a commit: the published 0.1.0 does mean pooling whatever the model,
# wrong for bge-m3 (CLS). Commit 9b28270b (2026-05-13, PR #63) reads pooling from `1_Pooling/config.json`.
MLXVLM_PINS=(
  "mlx==0.32.5"
  "mlx-vlm @ https://github.com/Neywa-Labs/mlx-vlm/archive/f7fcdbe30c6258aee2c4cc0455f61ecfa0bd3c0d.tar.gz"
  "transformers==5.26.0"
  "mlx-lm==0.32.2"
  "mlx-audio==0.6.9"
  "mlx-embeddings @ git+https://github.com/Blaizzy/mlx-embeddings@9b28270be81211f2b8daed0041aec65ea5dc4b28"
)
# Distributions pulled by the pins that the service never imports: only these are removed
# after install. Measured 2026-11-29: removing cryptography breaks "import mlx_vlm.server.cli", so it
# stays, like scipy, opencv-python, llguidance, mlx-audio, sounddevice and miniaudio.
MLXVLM_UNUSED=(
  "pyarrow" # pulled by datasets, never imported by the service
  "datasets" # evaluation and training, never imported by the service
  "pandas" # pulled by datasets, never imported by the service
  "hf-xet" # Hugging Face download, the second Python downloads nothing
)

DRY_RUN=0
SKIP_MLXVLM=0
OUT="$ROOT/dist"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --skip-mlxvlm) SKIP_MLXVLM=1 ;;
    --out)
      if [ "$#" -lt 2 ]; then
        echo "--out requires a folder" >&2
        exit 2
      fi
      OUT="$2"
      shift
      ;;
    -h | --help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$OUT" in
  /*) ;;
  *) OUT="$ROOT/$OUT" ;;
esac

STEP=0
WORK=""
APP=""
RES=""
PY_ROOT=""
PY_MAIN=""
PY_VLM=""
VERSION=""
BUILD=""
BIN_DIR=""
FINAL="$OUT/Odyssai-one.app"

step() {
  STEP="$1"
  echo "==> $1. $2"
}

say() {
  echo "    $*"
}

# External command: displayed and executed, or only displayed in --dry-run.
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "    [dry-run] $*"
    return 0
  fi
  echo "    + $*"
  "$@"
}

cleanup() {
  local rc=$?
  if [ "$DRY_RUN" -eq 0 ] && [ -n "$WORK" ] && [ -d "$WORK" ]; then
    rm -rf "$WORK"
  fi
  if [ "$rc" -ne 0 ]; then
    echo "FAILED at step $STEP (exit code $rc)" >&2
  fi
}
trap cleanup EXIT

# Root of the uv installation of Python 3.12 (two levels above bin/python3.12).
resolve_uv_python() {
  run uv python install 3.12
  if [ "$DRY_RUN" -eq 1 ]; then
    return 0
  fi
  local exe
  # --system: without it, uv returns the repo's .venv as soon as it exists (uv run pytest creates it), and a copy
  # of a venv has no libpython: the embedded Python does not start.
  exe="$(uv python find --system 3.12)"
  PY_ROOT="$(cd "$(dirname "$exe")/.." && pwd -P)"
  if [ ! -d "$PY_ROOT/lib/python3.12" ]; then
    echo "unexpected Python 3.12 root: $PY_ROOT" >&2
    exit 1
  fi
  say "uv root: $PY_ROOT"
}

# Private copy of an embedded Python (symlinks dereferenced). uv marks its installation EXTERNALLY-MANAGED
# to protect a system Python: `uv pip install` then refuses to write there. The copy is the app's private
# interpreter, not a system Python: the marker is removed from the copy only, never from the source.
copy_private_python() {
  run cp -RL "$PY_ROOT" "$1"
  run rm -f "$1/lib/python3.12/EXTERNALLY-MANAGED"
}

# Vendored model modules: same files as scripts/install-model-modules.sh (top-level *.py
# and the inkling_mlx folder), placed in mlx_lm/models/ of the given Python.
# Patches do NOT go into site-packages: install-model-modules.sh places them next to runner.py,
# and that is also the case here (engine/vendor/patches is copied at step 7, next to runner.py).
install_models() {
  local models="$1/lib/python3.12/site-packages/mlx_lm/models"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] cp engine/vendor/mlx_models/*.py and the inkling_mlx/ folder to $models"
    return 0
  fi
  if [ ! -d "$models" ]; then
    echo "mlx_lm/models missing: $models" >&2
    exit 1
  fi
  cp "$ROOT"/engine/vendor/mlx_models/*.py "$models/"
  cp -R "$ROOT/engine/vendor/mlx_models/inkling_mlx" "$models/"
  say "modules copied to $models"
}

# Pruning of an embedded Python (nothing is installed at launch: pip and setuptools are removed).
prune_python() {
  local py_root="$1" libdir="$1/lib" sp="$1/lib/python3.12/site-packages" d
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] pruning $py_root (stdlib test/idlelib/tkinter/turtledemo/ensurepip/lib2to3, Tcl/Tk, include/, share/, __pycache__, *.pyc, tests/test, pip, setuptools)"
    return 0
  fi
  for d in test idlelib tkinter turtledemo ensurepip lib2to3; do
    rm -rf "$libdir/python3.12/$d"
  done
  rm -rf "$libdir"/tcl* "$libdir"/tk* "$libdir"/itcl* "$libdir"/thread* \
    "$libdir"/libtcl* "$libdir"/libtk* "$libdir"/libitcl* "$libdir"/libthread*
  rm -rf "$py_root/include" "$py_root/share"
  find "$py_root" -type d -name __pycache__ -prune -exec rm -rf {} +
  find "$py_root" -type f -name '*.pyc' -delete
  rm -rf "$sp/pip" "$sp"/pip-*.dist-info "$sp/setuptools" "$sp"/setuptools-*.dist-info \
    "$sp/pkg_resources" "$sp/_distutils_hack" "$sp/distutils-precedence.pth"
  find "$sp" -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +
  say "pruning: $py_root"
}

# Import in an empty environment: Python must run without anything from the host.
check_import() {
  local py="$1" code="$2"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] env -i HOME=\$HOME PATH=/usr/bin:/bin $py -c \"$code\""
    return 0
  fi
  if ! env -i HOME="$HOME" PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 "$py" -c "$code"; then
    echo "FAILURE: import failed in $py" >&2
    exit 1
  fi
  say "imports OK: $py"
}

# Signing: each Mach-O one by one, from deepest to shallowest, then the binary, then the bundle.
sign_bundle() {
  local sign_id="$IDENTITY" ts_flag="--timestamp" macho="$WORK/macho.txt"
  local ordered="$WORK/ordered.txt" count=0 f
  if [ "$IDENTITY" != "-" ] && ! security find-identity -v -p codesigning | grep -F "\"$IDENTITY\"" >/dev/null; then
    echo "WARNING: identity '$IDENTITY' not found in keychain: ad hoc signature (-), not distributable." >&2
    sign_id="-"
  fi
  if [ "$sign_id" = "-" ]; then
    ts_flag=""
  fi
  while IFS= read -r f; do
    case "$(file -b "$f")" in
      *Mach-O*) printf '%s\n' "$f" ;;
    esac
  done < <(find "$APP" -type f) > "$macho"
  awk -F/ '{ print NF "\t" $0 }' "$macho" | sort -rn | cut -f2- > "$ordered"
  while IFS= read -r f; do
    if [ "$f" = "$APP/Contents/MacOS/OdyssaiOne" ]; then
      continue
    fi
    codesign --force --options runtime $ts_flag --sign "$sign_id" "$f" </dev/null
    count=$((count + 1))
  done < "$ordered"
  codesign --force --options runtime $ts_flag --sign "$sign_id" "$APP/Contents/MacOS/OdyssaiOne" </dev/null
  codesign --force --options runtime $ts_flag --sign "$sign_id" "$APP" </dev/null
  say "identity: $sign_id; Mach-O signed one by one: $count (+ main binary, + bundle)"
}

# Third-party licenses: a single list, produced by the main embedded Python (stdlib only) over the
# site-packages of each Python in the bundle. Python license: lib/python3.12/LICENSE.txt, which pruning does not
# remove; otherwise the one from the uv root (intact, never modified). LICENSE and NOTICE are copied alongside.
collect_licenses() {
  local lic="$PY_MAIN/lib/python3.12/LICENSE.txt" sp_args=()
  if [ ! -f "$lic" ]; then
    lic="$PY_ROOT/lib/python3.12/LICENSE.txt"
  fi
  if [ ! -f "$lic" ]; then
    echo "embedded Python LICENSE.txt not found" >&2
    exit 1
  fi
  sp_args=(--site-packages "$PY_MAIN/lib/python3.12/site-packages")
  if [ "$SKIP_MLXVLM" -eq 0 ]; then
    sp_args+=(--site-packages "$PY_VLM/lib/python3.12/site-packages")
  fi
  run "$PY_MAIN/bin/python3.12" "$ROOT/scripts/collect_licenses.py" "${sp_args[@]}" \
    --vendor "$ROOT/engine/vendor" --python-license "$lic" --output "$RES/THIRD-PARTY-LICENSES.txt"
  run cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$RES/"
  say "licenses: $RES/THIRD-PARTY-LICENSES.txt ($(wc -c < "$RES/THIRD-PARTY-LICENSES.txt" | tr -d ' ') bytes), LICENSE, NOTICE"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "MODE --dry-run: no command is executed, no file is modified."
fi
if [ "$SKIP_MLXVLM" -eq 1 ]; then
  echo "WARNING: --skip-mlxvlm: development build, the second Python (decision mode, mlx-vlm) is NOT embedded." >&2
fi

step 1 "Version and build number"
if [ ! -f "$ROOT/VERSION" ]; then
  echo "VERSION not found at the repository root" >&2
  exit 1
fi
VERSION="$(tr -d ' \t\r\n' < "$ROOT/VERSION")"
case "$VERSION" in
  "" | *[!0-9A-Za-z.+-]*)
    echo "invalid VERSION: '$VERSION'" >&2
    exit 1
    ;;
esac
BUILD_FILE="$ROOT/.build-number"
PREVIOUS=0
if [ -f "$BUILD_FILE" ]; then
  PREVIOUS="$(tr -d ' \t\r\n' < "$BUILD_FILE")"
fi
case "$PREVIOUS" in
  "" | *[!0-9]*)
    echo "invalid .build-number: '$PREVIOUS' (expected: an integer)" >&2
    exit 1
    ;;
esac
BUILD=$((10#$PREVIOUS + 1))
say "version $VERSION, build $BUILD"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] .build-number not written (current value: $PREVIOUS)"
else
  printf '%s\n' "$BUILD" > "$BUILD_FILE"
  say ".build-number = $BUILD"
fi

step 2 "Swift compilation (release)"
run swift build -c release --package-path "$ROOT/app" --product OdyssaiOne
if [ "$DRY_RUN" -eq 0 ]; then
  BIN_DIR="$(swift build -c release --package-path "$ROOT/app" --show-bin-path)"
  if [ ! -x "$BIN_DIR/OdyssaiOne" ]; then
    echo "OdyssaiOne binary missing after compilation: $BIN_DIR" >&2
    exit 1
  fi
  say "binary: $BIN_DIR/OdyssaiOne"
fi

step 3 "Bundle in a working folder, then Info.plist and PkgInfo"
if [ "$DRY_RUN" -eq 1 ]; then
  APP="<working-folder>/Odyssai-one.app"
  say "[dry-run] working folder: mktemp -d"
  say "[dry-run] Contents/MacOS/OdyssaiOne ; Contents/Info.plist from scripts/Info.plist.template (@VERSION@=$VERSION, @BUILD@=$BUILD) ; Contents/PkgInfo"
  say "[dry-run] cp assets/AppIcon.icns to Contents/Resources/AppIcon.icns"
else
  WORK="$(mktemp -d)"
  APP="$WORK/Odyssai-one.app"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
  cp "$BIN_DIR/OdyssaiOne" "$APP/Contents/MacOS/OdyssaiOne"
  sed -e "s/@VERSION@/$VERSION/g" -e "s/@BUILD@/$BUILD/g" "$ROOT/scripts/Info.plist.template" \
    > "$APP/Contents/Info.plist"
  printf 'APPL????' > "$APP/Contents/PkgInfo"
  cp "$ROOT/assets/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"
  plutil -lint "$APP/Contents/Info.plist"
  say "working bundle: $APP"
fi
RES="$APP/Contents/Resources"
PY_MAIN="$RES/python"
PY_VLM="$RES/python-mlxvlm"

step 4 "Main Python (runner) and engine requirements"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] root of uv python find --system 3.12 (uv python install 3.12 first)"
  say "[dry-run] cp -RL to $PY_MAIN, then remove the EXTERNALLY-MANAGED marker from the copy"
  say "[dry-run] uv pip install --python $PY_MAIN/bin/python3.12 --link-mode=copy -r engine/requirements.txt"
else
  resolve_uv_python
  copy_private_python "$PY_MAIN"
  run uv pip install --python "$PY_MAIN/bin/python3.12" --link-mode=copy -r "$ROOT/engine/requirements.txt"
fi

step 5 "Vendored model modules in mlx_lm/models (main)"
install_models "$PY_MAIN"

step 6 "Second Python (mlx-vlm, mlx-lm, mlx-audio, mlx-embeddings)"
if [ "$SKIP_MLXVLM" -eq 1 ]; then
  say "skipped (--skip-mlxvlm): no python-mlxvlm in the bundle"
elif [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] cp -RL from the same uv root to $PY_VLM, then remove the EXTERNALLY-MANAGED marker"
  say "[dry-run] uv pip install --python $PY_VLM/bin/python3.12 --link-mode=copy ${MLXVLM_PINS[*]}"
  say "[dry-run] uv pip uninstall --python $PY_VLM/bin/python3.12 ${MLXVLM_UNUSED[*]}"
  for vlm_patch in "$ROOT"/scripts/patches/mlx-vlm-*.patch; do
    say "[dry-run] patch -p1 -d $PY_VLM/lib/python3.12/site-packages < scripts/patches/$(basename "$vlm_patch")"
  done
  say "[dry-run] vendored mlx_lm modules also copied into this Python (mlx-lm is still installed by the pins)"
else
  copy_private_python "$PY_VLM"
  run uv pip install --python "$PY_VLM/bin/python3.12" --link-mode=copy "${MLXVLM_PINS[@]}"
  run uv pip uninstall --python "$PY_VLM/bin/python3.12" "${MLXVLM_UNUSED[@]}"
  # Without --backup-if-mismatch a shifted context would pass silently; -F0 forbids it: the patch
  # applies exactly or the build stops.
  for vlm_patch in "$ROOT"/scripts/patches/mlx-vlm-*.patch; do
    run patch -p1 -s -F0 --no-backup-if-mismatch -d "$PY_VLM/lib/python3.12/site-packages" -i "$vlm_patch"
  done
  # mlx-lm is still installed in the second Python (pins above): its vendored models are copied there.
  install_models "$PY_VLM"
fi

step 7 "Engine: engine/one, engine/vendor and engine/vlm (no __pycache__, no engine/tests)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] cp -R engine/one engine/vendor engine/vlm to $RES/engine/"
  say "[dry-run] cp VERSION to $RES/VERSION (engine/one/__init__.py reads VERSION at parents[2] of its file)"
else
  mkdir -p "$RES/engine"
  cp -R "$ROOT/engine/one" "$ROOT/engine/vendor" "$ROOT/engine/vlm" "$RES/engine/"
  find "$RES/engine" -type d -name __pycache__ -prune -exec rm -rf {} +
  find "$RES/engine" -type f -name '*.pyc' -delete
  # engine/one/__init__.py reads VERSION at parents[2] of its file: in the repo that is the root, in the
  # bundle it is Contents/Resources. Without this file the server does not start.
  cp "$ROOT/VERSION" "$RES/VERSION"
  # Build number read by engine/one/sysinfo.py (GET /health and /v1/status): which build runs on a node.
  printf '%s\n' "$BUILD" > "$RES/BUILD"
  say "engine copied to $RES/engine, VERSION and BUILD in $RES"
fi

step 8 "Pruning of the embedded Pythons"
prune_python "$PY_MAIN"
if [ "$SKIP_MLXVLM" -eq 0 ]; then
  prune_python "$PY_VLM"
fi

step 9 "Third-party licenses: THIRD-PARTY-LICENSES.txt, LICENSE and NOTICE in Resources"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] python scripts/collect_licenses.py --site-packages <python>/lib/python3.12/site-packages (+ python-mlxvlm if present) --vendor engine/vendor --python-license lib/python3.12/LICENSE.txt --output Contents/Resources/THIRD-PARTY-LICENSES.txt"
  say "[dry-run] cp LICENSE NOTICE to Contents/Resources/"
else
  collect_licenses
fi

step 10 "Import check before signing (empty environment)"
check_import "$PY_MAIN/bin/python3.12" "import mlx.core, mlx_lm, transformers, numpy, tiktoken; import mlx_lm.models.glm5_next"
if [ "$SKIP_MLXVLM" -eq 0 ]; then
  # The mlx-vlm runner (engine/vlm/runner_vlm.py) is loaded as vendored, with the mlx-vlm modules it
  # only imports when loading a model (drafters, generation, template, tools).
  check_import "$PY_VLM/bin/python3.12" "import mlx.core, mlx_vlm, mlx_vlm.server.cli, mlx_lm, mlx_audio, mlx_embeddings, transformers; import mlx_vlm.generate, mlx_vlm.prompt_utils, mlx_vlm.speculative.drafters, mlx_vlm.tools.registry; import mlx_vlm.models.inkling2, mlx_vlm.models.qwen4_moe; import mlx_embeddings.models.pooling, mlx_embeddings.models.xlm_roberta; import runpy; runpy.run_path('$RES/engine/vlm/runner_vlm.py', run_name='controle'); runpy.run_path('$RES/engine/vlm/runner_embed.py', run_name='controle')"
fi

step 11 "Signing (hardened runtime, Mach-O one by one)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] identity: $IDENTITY if present in the keychain (security find-identity -v -p codesigning), else ad hoc (-)"
  say "[dry-run] each Mach-O file (file -b), from deepest to shallowest: codesign --force --options runtime --timestamp --sign ..."
  say "[dry-run] then Contents/MacOS/OdyssaiOne, then the bundle (ad hoc: without --timestamp)"
else
  sign_bundle
fi

step 12 "Signature verification"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] codesign --verify --deep --strict --verbose=2 $APP"
  say "[dry-run] spctl --assess --type execute -vv $APP (informational)"
else
  codesign --verify --deep --strict --verbose=2 "$APP"
  say "codesign --verify : OK"
  echo "    spctl (informational, no notarization at this stage):"
  spctl --assess --type execute -vv "$APP" 2>&1 || true
fi

step 13 "Installation into $OUT and sizes"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] mv working bundle to $FINAL (replaces the old one)"
  say "[dry-run] du -sh $FINAL, Contents/Resources/python, python-mlxvlm (if present), engine"
else
  mkdir -p "$OUT"
  rm -rf "$FINAL"
  mv "$APP" "$FINAL"
  say "installed: $FINAL"
  du -sh "$FINAL" "$FINAL/Contents/Resources/python" "$FINAL/Contents/Resources/engine"
  if [ -d "$FINAL/Contents/Resources/python-mlxvlm" ]; then
    du -sh "$FINAL/Contents/Resources/python-mlxvlm"
  else
    say "python-mlxvlm: absent (--skip-mlxvlm)"
  fi
fi

step 14 "Summary"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] the OK line would be displayed here"
  exit 0
fi
echo "OK -> $FINAL v$VERSION (build $BUILD)"
