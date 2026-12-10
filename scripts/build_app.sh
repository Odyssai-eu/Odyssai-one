#!/usr/bin/env bash
# Assemble dist/Odyssai-one.app : app Swift, deux environnements Python embarques, moteur, le tout signe.
#
#   scripts/build_app.sh [--dry-run] [--skip-mlxvlm] [--out <dossier>]
#
#   --dry-run       affiche les quatorze etapes, n'execute rien, ne touche ni dist/ ni .build-number
#   --skip-mlxvlm   n'embarque pas le second Python (mlx-vlm, mode decision) : build de developpement
#   --out <dossier> sortie (defaut : dist/ a la racine du depot ; un chemin relatif part de la racine)
#
# Variable : CODESIGN_IDENTITY (defaut : l'identite Developer ID de Sophie). Absente du trousseau, la
# signature retombe sur ad hoc (-) avec un avertissement.
#
# Chaque execution reelle incremente .build-number : le numero de build n'est jamais ecrit en dur.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_IDENTITY="Developer ID Application: Dupont Sophie (U2YXX868N2)"
IDENTITY="${CODESIGN_IDENTITY:-$DEFAULT_IDENTITY}"
# Second Python (python-mlxvlm) : environnement de service general, il porte mlx-lm, mlx-vlm, mlx-audio
# et mlx-embeddings (decision, drafters par mlx_vlm.server, audio, embeddings). Les trois premiers pins
# sont identiques a MLXVLM_PINS de scripts/decision/install-decision.sh (OdyssAI-X) : a changer
# ensemble, jamais seul. mlx-lm et mlx-audio sont les versions que uv resout avec eux (mesure 2026-11-29).
# mlx-vlm est epingle a un commit : aucune version publiee n'a a la fois `inkling2` (Inkling 2 mini) et
# `qwen4_moe` (Qwen4-35B-A3B). f7fcdbe3 (Neywa-Labs/mlx-vlm, ex-Blaizzy, main du 2026-12-04) porte les
# deux ; mlx 0.32.5, transformers 5.26.0 et mlx-audio 0.6.9 sont les versions du venv valide avec lui
# (mlxconvert f973966, overlays/mlx_vlm-qwen4/requirements.lock).
# scripts/patches/mlx-vlm-qwen4.patch est pose sur ce commit apres l'install : PR amont #2899 et #2900
# (encore en draft) et le store PLE a un map par fichier, sans lequel Qwen4-35B-A3B-Q6h16-ng8 ne se
# charge pas (EMFILE). Il part quand l'amont a fusionne les trois : changer le commit et retirer le patch.
# scripts/patches/mlx-vlm-deepseekocr.patch donne a DeepseekOCRProcessor son propre from_pretrained : sans
# lui, AutoTokenizer suit l'auto_map du checkpoint vers son code PyTorch (torch, addict...) et DeepSeek-OCR
# ne se charge pas. Unlimited-OCR, qui en herite, avait deja le sien.
# scripts/patches/mlx-vlm-lfm3-dspark.patch ouvre LFM3 aux drafters DSpark/DFlash : le modele expose ses
# etats caches aux couches demandees, sa convolution courte passe par `update_window` (le rejet d'un
# brouillon est annule par la transaction de cache commune) et il declare `rollback_speculative_cache`.
# Sans drafter, la sortie est identique a l'amont (mesure 2026-12-08, 4 prompts, glouton).
# scripts/patches/mlx-vlm-nanbeige.patch apporte Nanbeige4.3 (transformer boucle, model_type `nanbeige`)
# a mlx-vlm, absent de l'amont, pour son drafter DFlash2 : la pile de couches tourne `num_loops` fois, le
# drafter vise la pile deroulee (index loop * couches + couche, sortie de la couche) et le modele declare
# sa profondeur deroulee (`target_layer_count`), que le test de compatibilite lit avant le compte des
# couches physiques ; il ajoute aussi `dflash2` a la table des genres de drafter, sans quoi le runner le
# refuse comme « pas un drafter ». Enfin `nanbeige` rejoint les modeles dont le template porte deja le
# BOS (should_add_special_tokens) : sinon le prompt commence par deux BOS et la reponse change (17 x 23 :
# 401 au lieu de 391, logits du modele identiques a mlx-lm a 0,0 pres). Mesure 2026-12-10 (Q8h16, 3 prompts) : 51 % des jetons proposes acceptes, 2,1 jetons
# par passe ; en lisant l'entree de la couche, 30 %.
# Tous les scripts/patches/mlx-vlm-*.patch sont poses, dans l'ordre alphabetique.
# mlx-embeddings est epingle a un commit : la 0.1.0 publiee fait un pooling moyen quel que soit le modele,
# faux pour bge-m3 (CLS). Le commit 9b28270b (2026-05-13, PR #63) lit le pooling dans `1_Pooling/config.json`.
MLXVLM_PINS=(
  "mlx==0.32.5"
  "mlx-vlm @ https://github.com/Neywa-Labs/mlx-vlm/archive/f7fcdbe30c6258aee2c4cc0455f61ecfa0bd3c0d.tar.gz"
  "transformers==5.26.0"
  "mlx-lm==0.32.2"
  "mlx-audio==0.6.9"
  "mlx-embeddings @ git+https://github.com/Blaizzy/mlx-embeddings@9b28270be81211f2b8daed0041aec65ea5dc4b28"
)
# Distributions tirees par les pins que le service n'importe jamais : seules celles-ci sont retirees
# apres l'install. Mesure 2026-11-29 : retirer cryptography casse "import mlx_vlm.server.cli", donc il
# reste, comme scipy, opencv-python, llguidance, mlx-audio, sounddevice et miniaudio.
MLXVLM_UNUSED=(
  "pyarrow" # tire par datasets, jamais importe au service
  "datasets" # evaluation et entrainement, jamais importe au service
  "pandas" # tire par datasets, jamais importe au service
  "hf-xet" # telechargement Hugging Face, le second Python ne telecharge rien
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
        echo "--out demande un dossier" >&2
        exit 2
      fi
      OUT="$2"
      shift
      ;;
    -h | --help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "option inconnue : $1" >&2; exit 2 ;;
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

# Commande externe : affichee et executee, ou seulement affichee en --dry-run.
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
    echo "ECHEC a l'etape $STEP (code de sortie $rc)" >&2
  fi
}
trap cleanup EXIT

# Racine de l'installation uv de Python 3.12 (deux niveaux au-dessus de bin/python3.12).
resolve_uv_python() {
  run uv python install 3.12
  if [ "$DRY_RUN" -eq 1 ]; then
    return 0
  fi
  local exe
  # --system : sans lui, uv rend le .venv du depot des qu'il existe (uv run pytest le cree), et la copie
  # d'un venv n'a pas de libpython : le Python embarque ne demarre pas.
  exe="$(uv python find --system 3.12)"
  PY_ROOT="$(cd "$(dirname "$exe")/.." && pwd -P)"
  if [ ! -d "$PY_ROOT/lib/python3.12" ]; then
    echo "racine Python 3.12 inattendue : $PY_ROOT" >&2
    exit 1
  fi
  say "racine uv : $PY_ROOT"
}

# Copie privee d'un Python embarque (liens dereferences). uv marque son installation EXTERNALLY-MANAGED
# pour proteger un Python systeme : `uv pip install` refuse alors d'y ecrire. La copie est l'interpreteur
# prive de l'app, pas un Python systeme : le marqueur est retire de la copie seulement, jamais de la source.
copy_private_python() {
  run cp -RL "$PY_ROOT" "$1"
  run rm -f "$1/lib/python3.12/EXTERNALLY-MANAGED"
}

# Modules de modeles vendorises : memes fichiers que scripts/install-model-modules.sh (top-level *.py
# et le dossier inkling_mlx), poses dans mlx_lm/models/ du Python donne.
# Les patches ne vont PAS dans site-packages : install-model-modules.sh les pose a cote de runner.py,
# et c'est aussi le cas ici (engine/vendor/patches est copie a l'etape 7, a cote de runner.py).
install_models() {
  local models="$1/lib/python3.12/site-packages/mlx_lm/models"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] cp engine/vendor/mlx_models/*.py et du dossier inkling_mlx/ vers $models"
    return 0
  fi
  if [ ! -d "$models" ]; then
    echo "mlx_lm/models absent : $models" >&2
    exit 1
  fi
  cp "$ROOT"/engine/vendor/mlx_models/*.py "$models/"
  cp -R "$ROOT/engine/vendor/mlx_models/inkling_mlx" "$models/"
  say "modules copies dans $models"
}

# Elagage d'un Python embarque (rien n'est installe au lancement : pip et setuptools partent).
prune_python() {
  local py_root="$1" libdir="$1/lib" sp="$1/lib/python3.12/site-packages" d
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] elagage de $py_root (stdlib test/idlelib/tkinter/turtledemo/ensurepip/lib2to3, Tcl/Tk, include/, share/, __pycache__, *.pyc, tests/test, pip, setuptools)"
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
  say "elagage : $py_root"
}

# Import dans un environnement vide : le Python doit tourner sans rien d'hote.
check_import() {
  local py="$1" code="$2"
  if [ "$DRY_RUN" -eq 1 ]; then
    say "[dry-run] env -i HOME=\$HOME PATH=/usr/bin:/bin $py -c \"$code\""
    return 0
  fi
  if ! env -i HOME="$HOME" PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 "$py" -c "$code"; then
    echo "ECHEC : l'import a echoue dans $py" >&2
    exit 1
  fi
  say "imports OK : $py"
}

# Signature : chaque Mach-O un par un, du plus profond au moins profond, puis le binaire, puis le bundle.
sign_bundle() {
  local sign_id="$IDENTITY" ts_flag="--timestamp" macho="$WORK/macho.txt"
  local ordered="$WORK/ordered.txt" count=0 f
  if [ "$IDENTITY" != "-" ] && ! security find-identity -v -p codesigning | grep -F "\"$IDENTITY\"" >/dev/null; then
    echo "AVERTISSEMENT : identite '$IDENTITY' absente du trousseau : signature ad hoc (-), non distribuable." >&2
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
  say "identite : $sign_id ; Mach-O signes un par un : $count (+ binaire principal, + bundle)"
}

# Licences tierces : une seule liste, produite par le Python embarque principal (stdlib seule) sur les
# site-packages de chaque Python du bundle. Licence Python : lib/python3.12/LICENSE.txt, que l'elagage ne
# retire pas ; sinon celle de la racine uv (intacte, jamais modifiee). LICENSE et NOTICE sont copies a cote.
collect_licenses() {
  local lic="$PY_MAIN/lib/python3.12/LICENSE.txt" sp_args=()
  if [ ! -f "$lic" ]; then
    lic="$PY_ROOT/lib/python3.12/LICENSE.txt"
  fi
  if [ ! -f "$lic" ]; then
    echo "LICENSE.txt du Python embarque introuvable" >&2
    exit 1
  fi
  sp_args=(--site-packages "$PY_MAIN/lib/python3.12/site-packages")
  if [ "$SKIP_MLXVLM" -eq 0 ]; then
    sp_args+=(--site-packages "$PY_VLM/lib/python3.12/site-packages")
  fi
  run "$PY_MAIN/bin/python3.12" "$ROOT/scripts/collect_licenses.py" "${sp_args[@]}" \
    --vendor "$ROOT/engine/vendor" --python-license "$lic" --output "$RES/THIRD-PARTY-LICENSES.txt"
  run cp "$ROOT/LICENSE" "$ROOT/NOTICE" "$RES/"
  say "licences : $RES/THIRD-PARTY-LICENSES.txt ($(wc -c < "$RES/THIRD-PARTY-LICENSES.txt" | tr -d ' ') octets), LICENSE, NOTICE"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "MODE --dry-run : aucune commande n'est executee, aucun fichier n'est modifie."
fi
if [ "$SKIP_MLXVLM" -eq 1 ]; then
  echo "AVERTISSEMENT : --skip-mlxvlm : build de developpement, le second Python (mode decision, mlx-vlm) n'est PAS embarque." >&2
fi

step 1 "Version et numero de build"
if [ ! -f "$ROOT/VERSION" ]; then
  echo "VERSION introuvable a la racine du depot" >&2
  exit 1
fi
VERSION="$(tr -d ' \t\r\n' < "$ROOT/VERSION")"
case "$VERSION" in
  "" | *[!0-9A-Za-z.+-]*)
    echo "VERSION invalide : '$VERSION'" >&2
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
    echo ".build-number invalide : '$PREVIOUS' (attendu : un entier)" >&2
    exit 1
    ;;
esac
BUILD=$((10#$PREVIOUS + 1))
say "version $VERSION, build $BUILD"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] .build-number non ecrit (valeur actuelle : $PREVIOUS)"
else
  printf '%s\n' "$BUILD" > "$BUILD_FILE"
  say ".build-number = $BUILD"
fi

step 2 "Compilation Swift (release)"
run swift build -c release --package-path "$ROOT/app" --product OdyssaiOne
if [ "$DRY_RUN" -eq 0 ]; then
  BIN_DIR="$(swift build -c release --package-path "$ROOT/app" --show-bin-path)"
  if [ ! -x "$BIN_DIR/OdyssaiOne" ]; then
    echo "binaire OdyssaiOne absent apres la compilation : $BIN_DIR" >&2
    exit 1
  fi
  say "binaire : $BIN_DIR/OdyssaiOne"
fi

step 3 "Bundle dans un dossier de travail, puis Info.plist et PkgInfo"
if [ "$DRY_RUN" -eq 1 ]; then
  APP="<dossier-de-travail>/Odyssai-one.app"
  say "[dry-run] dossier de travail : mktemp -d"
  say "[dry-run] Contents/MacOS/OdyssaiOne ; Contents/Info.plist depuis scripts/Info.plist.template (@VERSION@=$VERSION, @BUILD@=$BUILD) ; Contents/PkgInfo"
  say "[dry-run] cp assets/AppIcon.icns vers Contents/Resources/AppIcon.icns"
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
  say "bundle de travail : $APP"
fi
RES="$APP/Contents/Resources"
PY_MAIN="$RES/python"
PY_VLM="$RES/python-mlxvlm"

step 4 "Python principal (runner) et requirements du moteur"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] racine de uv python find --system 3.12 (uv python install 3.12 d'abord)"
  say "[dry-run] cp -RL vers $PY_MAIN, puis retrait du marqueur EXTERNALLY-MANAGED de la copie"
  say "[dry-run] uv pip install --python $PY_MAIN/bin/python3.12 --link-mode=copy -r engine/requirements.txt"
else
  resolve_uv_python
  copy_private_python "$PY_MAIN"
  run uv pip install --python "$PY_MAIN/bin/python3.12" --link-mode=copy -r "$ROOT/engine/requirements.txt"
fi

step 5 "Modules de modeles vendorises dans mlx_lm/models (principal)"
install_models "$PY_MAIN"

step 6 "Second Python (mlx-vlm, mlx-lm, mlx-audio, mlx-embeddings)"
if [ "$SKIP_MLXVLM" -eq 1 ]; then
  say "ignore (--skip-mlxvlm) : pas de python-mlxvlm dans le bundle"
elif [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] cp -RL de la meme racine uv vers $PY_VLM, puis retrait du marqueur EXTERNALLY-MANAGED"
  say "[dry-run] uv pip install --python $PY_VLM/bin/python3.12 --link-mode=copy ${MLXVLM_PINS[*]}"
  say "[dry-run] uv pip uninstall --python $PY_VLM/bin/python3.12 ${MLXVLM_UNUSED[*]}"
  for vlm_patch in "$ROOT"/scripts/patches/mlx-vlm-*.patch; do
    say "[dry-run] patch -p1 -d $PY_VLM/lib/python3.12/site-packages < scripts/patches/$(basename "$vlm_patch")"
  done
  say "[dry-run] modules vendorises mlx_lm copies aussi dans ce Python (mlx-lm y est toujours installe par les pins)"
else
  copy_private_python "$PY_VLM"
  run uv pip install --python "$PY_VLM/bin/python3.12" --link-mode=copy "${MLXVLM_PINS[@]}"
  run uv pip uninstall --python "$PY_VLM/bin/python3.12" "${MLXVLM_UNUSED[@]}"
  # Sans --backup-if-mismatch un contexte decale passerait en silence ; -F0 l'interdit : le patch
  # s'applique exactement ou le build s'arrete.
  for vlm_patch in "$ROOT"/scripts/patches/mlx-vlm-*.patch; do
    run patch -p1 -s -F0 --no-backup-if-mismatch -d "$PY_VLM/lib/python3.12/site-packages" -i "$vlm_patch"
  done
  # mlx-lm est toujours installe dans le second Python (pins ci-dessus) : ses modeles vendorises y sont copies.
  install_models "$PY_VLM"
fi

step 7 "Moteur : engine/one, engine/vendor et engine/vlm (sans __pycache__, sans engine/tests)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] cp -R engine/one engine/vendor engine/vlm vers $RES/engine/"
  say "[dry-run] cp VERSION vers $RES/VERSION (engine/one/__init__.py lit VERSION a parents[2] de son fichier)"
else
  mkdir -p "$RES/engine"
  cp -R "$ROOT/engine/one" "$ROOT/engine/vendor" "$ROOT/engine/vlm" "$RES/engine/"
  find "$RES/engine" -type d -name __pycache__ -prune -exec rm -rf {} +
  find "$RES/engine" -type f -name '*.pyc' -delete
  # engine/one/__init__.py lit VERSION a parents[2] de son fichier : dans le depot c'est la racine, dans le
  # bundle c'est Contents/Resources. Sans ce fichier le serveur ne demarre pas.
  cp "$ROOT/VERSION" "$RES/VERSION"
  # Numero de build lu par engine/one/sysinfo.py (GET /health et /v1/status) : quel build tourne sur un noeud.
  printf '%s\n' "$BUILD" > "$RES/BUILD"
  say "moteur copie dans $RES/engine, VERSION et BUILD dans $RES"
fi

step 8 "Elagage des Python embarques"
prune_python "$PY_MAIN"
if [ "$SKIP_MLXVLM" -eq 0 ]; then
  prune_python "$PY_VLM"
fi

step 9 "Licences tierces : THIRD-PARTY-LICENSES.txt, LICENSE et NOTICE dans Resources"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] python scripts/collect_licenses.py --site-packages <python>/lib/python3.12/site-packages (+ python-mlxvlm si present) --vendor engine/vendor --python-license lib/python3.12/LICENSE.txt --output Contents/Resources/THIRD-PARTY-LICENSES.txt"
  say "[dry-run] cp LICENSE NOTICE vers Contents/Resources/"
else
  collect_licenses
fi

step 10 "Verification d'import avant signature (environnement vide)"
check_import "$PY_MAIN/bin/python3.12" "import mlx.core, mlx_lm, transformers, numpy, tiktoken; import mlx_lm.models.glm5_next"
if [ "$SKIP_MLXVLM" -eq 0 ]; then
  # Le runner mlx-vlm (engine/vlm/runner_vlm.py) est charge tel qu'embarque, avec les modules mlx-vlm qu'il
  # n'importe qu'au chargement d'un modele (drafters, generation, gabarit, outils).
  check_import "$PY_VLM/bin/python3.12" "import mlx.core, mlx_vlm, mlx_vlm.server.cli, mlx_lm, mlx_audio, mlx_embeddings, transformers; import mlx_vlm.generate, mlx_vlm.prompt_utils, mlx_vlm.speculative.drafters, mlx_vlm.tools.registry; import mlx_vlm.models.inkling2, mlx_vlm.models.qwen4_moe; import mlx_embeddings.models.pooling, mlx_embeddings.models.xlm_roberta; import runpy; runpy.run_path('$RES/engine/vlm/runner_vlm.py', run_name='controle'); runpy.run_path('$RES/engine/vlm/runner_embed.py', run_name='controle')"
fi

step 11 "Signature (hardened runtime, Mach-O un par un)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] identite : $IDENTITY si presente au trousseau (security find-identity -v -p codesigning), sinon ad hoc (-)"
  say "[dry-run] chaque fichier Mach-O (file -b), du plus profond au moins profond : codesign --force --options runtime --timestamp --sign ..."
  say "[dry-run] puis Contents/MacOS/OdyssaiOne, puis le bundle (ad hoc : sans --timestamp)"
else
  sign_bundle
fi

step 12 "Verification de la signature"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] codesign --verify --deep --strict --verbose=2 $APP"
  say "[dry-run] spctl --assess --type execute -vv $APP (informatif)"
else
  codesign --verify --deep --strict --verbose=2 "$APP"
  say "codesign --verify : OK"
  echo "    spctl (informatif, pas de notarisation a ce stade) :"
  spctl --assess --type execute -vv "$APP" 2>&1 || true
fi

step 13 "Installation dans $OUT et tailles"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] mv bundle de travail vers $FINAL (remplace l'ancien)"
  say "[dry-run] du -sh $FINAL, Contents/Resources/python, python-mlxvlm (si present), engine"
else
  mkdir -p "$OUT"
  rm -rf "$FINAL"
  mv "$APP" "$FINAL"
  say "installe : $FINAL"
  du -sh "$FINAL" "$FINAL/Contents/Resources/python" "$FINAL/Contents/Resources/engine"
  if [ -d "$FINAL/Contents/Resources/python-mlxvlm" ]; then
    du -sh "$FINAL/Contents/Resources/python-mlxvlm"
  else
    say "python-mlxvlm : absent (--skip-mlxvlm)"
  fi
fi

step 14 "Resume"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] la ligne OK serait affichee ici"
  exit 0
fi
echo "OK -> $FINAL v$VERSION (build $BUILD)"
