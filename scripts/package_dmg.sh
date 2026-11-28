#!/usr/bin/env bash
# Assemble le dmg distribuable de l'app : signe, notarise, agrafe (app puis dmg), verifie Gatekeeper.
#
#   scripts/package_dmg.sh [--dry-run] [--app <chemin>] [--out <dossier>] [--skip-notarize]
#
#   --dry-run        affiche les dix etapes, n'execute rien, ne soumet rien a Apple
#   --app <chemin>   app a empaqueter (defaut : dist/Odyssai-one.app)
#   --out <dossier>  dossier du dmg (defaut : dist/ ; un chemin relatif part de la racine du depot)
#   --skip-notarize  dmg signe mais non notarise : essais locaux seulement, Gatekeeper le refusera
#
# Variables :
#   CODESIGN_IDENTITY  identite de signature (defaut : l'identite Developer ID de Sophie)
#   AC_API_KEY_DIR     dossier de la cle App Store Connect (defaut : ~/.appstoreconnect),
#                      avec AuthKey_<ID>.p8 et un fichier ids qui contient l'UUID de l'emetteur
#   AC_NOTARY_PROFILE  profil trousseau notarytool : utilise seulement si la cle est absente
#
# La version et le build viennent de Contents/Info.plist de l'app, jamais du compteur de build du depot.
# Aucun secret n'est affiche : ni le chemin de la cle, ni son identifiant, ni l'UUID de l'emetteur.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_IDENTITY="Developer ID Application: Dupont Sophie (U2YXX868N2)"
IDENTITY="${CODESIGN_IDENTITY:-$DEFAULT_IDENTITY}"
KEY_DIR="${AC_API_KEY_DIR:-$HOME/.appstoreconnect}"
PROFILE="${AC_NOTARY_PROFILE:-}"

DRY_RUN=0
SKIP_NOTARIZE=0
APP="$ROOT/dist/Odyssai-one.app"
OUT="$ROOT/dist"
while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --skip-notarize) SKIP_NOTARIZE=1 ;;
    --app)
      if [ "$#" -lt 2 ]; then
        echo "--app demande un chemin" >&2
        exit 2
      fi
      APP="$2"
      shift
      ;;
    --out)
      if [ "$#" -lt 2 ]; then
        echo "--out demande un dossier" >&2
        exit 2
      fi
      OUT="$2"
      shift
      ;;
    -h | --help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "option inconnue : $1" >&2; exit 2 ;;
  esac
  shift
done
case "$APP" in
  /*) ;;
  *) APP="$ROOT/$APP" ;;
esac
case "$OUT" in
  /*) ;;
  *) OUT="$ROOT/$OUT" ;;
esac

STEP=0
TMP=""
VERSION=""
BUILD=""
DMG=""
SUB_ID=""
NOTARY_ARGS=()

cleanup() {
  local rc=$?
  if [ -n "$TMP" ] && [ -d "$TMP" ]; then
    rm -rf "$TMP"
  fi
  if [ "$rc" -ne 0 ]; then
    echo "ECHEC a l'etape $STEP (code de sortie $rc)" >&2
  fi
}
trap cleanup EXIT

die() {
  echo "ERREUR : $*" >&2
  exit 1
}

step() {
  STEP="$1"
  echo "==> $1. $2"
}

say() {
  echo "    $*"
}

# Commande externe sans secret : affichee et executee, ou seulement affichee en --dry-run.
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "    [dry-run] $*"
    return 0
  fi
  echo "    + $*"
  "$@"
}

# Soumission a la notarisation. Les identifiants ne sont jamais affiches. Pose SUB_ID.
notarize() {
  local archive="$1" label="$2" log rc=0 status
  log="$TMP/notary-$(basename "$archive").txt"
  say "soumission de $label a Apple, attente du verdict (identifiants masques)"
  xcrun notarytool submit "$archive" "${NOTARY_ARGS[@]}" --wait 2>&1 | tee "$log" || rc=$?
  SUB_ID="$(sed -n 's/^[[:space:]]*id: *//p' "$log" | head -1)"
  status="$(sed -n 's/^[[:space:]]*status: *//p' "$log" | tail -1)"
  if [ "$rc" -ne 0 ] || [ "$status" != "Accepted" ]; then
    echo "ECHEC de la notarisation de $label : statut '${status:-inconnu}'" >&2
    if [ -n "$SUB_ID" ]; then
      echo "--- notarytool log $SUB_ID ---" >&2
      xcrun notarytool log "$SUB_ID" "${NOTARY_ARGS[@]}" || true
    fi
    exit 1
  fi
  say "notarisation acceptee : $label (soumission $SUB_ID)"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "MODE --dry-run : aucune commande n'est executee, rien n'est soumis a Apple."
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  echo "AVERTISSEMENT : --skip-notarize : dmg non notarise, a ne pas distribuer." >&2
  TMP="$(mktemp -d)"
else
  TMP="$(mktemp -d)"
fi

step 1 "Version, build et signature de l'app"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] lit CFBundleShortVersionString et CFBundleVersion dans $APP/Contents/Info.plist"
  say "[dry-run] codesign --verify --deep --strict ; refuse une signature ad hoc sauf avec --skip-notarize"
else
  [ -d "$APP" ] || die "app introuvable : $APP"
  PLIST="$APP/Contents/Info.plist"
  [ -f "$PLIST" ] || die "Info.plist absent dans $APP"
  VERSION="$(plutil -extract CFBundleShortVersionString raw -o - "$PLIST")"
  BUILD="$(plutil -extract CFBundleVersion raw -o - "$PLIST")"
  [ -n "$VERSION" ] && [ -n "$BUILD" ] || die "version ou build absent de $PLIST"
  codesign --verify --deep --strict "$APP" || die "signature de $APP invalide"
  AUTHORITY="$(codesign -dvv "$APP" 2>&1 || true)"
  if ! grep -q "Authority=Developer ID Application" <<<"$AUTHORITY"; then
    if [ "$SKIP_NOTARIZE" -eq 0 ]; then
      die "$APP n'est pas signee Developer ID (signature ad hoc) : non distribuable. Reconstruire avec CODESIGN_IDENTITY, ou --skip-notarize pour un essai local"
    fi
    echo "AVERTISSEMENT : $APP n'est pas signee Developer ID : dmg d'essai uniquement." >&2
  fi
  DMG="$OUT/Odyssai-one-$VERSION.dmg"
  say "version $VERSION, build $BUILD"
fi

step 2 "Identifiants de notarisation"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] cle AuthKey_<ID>.p8 et issuer (fichier ids) dans $KEY_DIR, sinon AC_NOTARY_PROFILE"
  say "[dry-run] sans identifiant : arret avant toute soumission"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "notarisation sautee (--skip-notarize)"
else
  KEY_FILE="$(ls "$KEY_DIR"/AuthKey_*.p8 2>/dev/null | head -1 || true)"
  ISSUER="$(grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' "$KEY_DIR/ids" 2>/dev/null | head -1 || true)"
  if [ -n "$KEY_FILE" ] && [ -n "$ISSUER" ]; then
    KEY_ID="$(basename "$KEY_FILE" .p8)"
    KEY_ID="${KEY_ID#AuthKey_}"
    NOTARY_ARGS=(--key "$KEY_FILE" --key-id "$KEY_ID" --issuer "$ISSUER")
    say "identifiants : cle App Store Connect de $KEY_DIR"
  elif [ -n "$PROFILE" ]; then
    NOTARY_ARGS=(--keychain-profile "$PROFILE")
    say "identifiants : profil trousseau AC_NOTARY_PROFILE"
  else
    die "aucun identifiant de notarisation : deposer AuthKey_<ID>.p8 et son fichier ids dans $KEY_DIR, ou definir AC_NOTARY_PROFILE. Rien n'a ete soumis."
  fi
fi

step 3 "Notarisation de l'app (zip puis soumission)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] ditto -c -k --keepParent $APP <dossier temporaire>/app.zip"
  say "[dry-run] xcrun notarytool submit <zip> --wait (identifiants masques), statut attendu : Accepted"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "sautee (--skip-notarize)"
else
  ditto -c -k --keepParent "$APP" "$TMP/app.zip"
  notarize "$TMP/app.zip" "l'app"
fi

step 4 "Agrafage du ticket sur l'app"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] xcrun stapler staple $APP"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "sautee (--skip-notarize)"
else
  run xcrun stapler staple "$APP"
fi

step 5 "Creation du dmg (app et lien Applications)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] dossier temporaire : copie de l'app + lien Applications vers /Applications"
  say "[dry-run] hdiutil create -volname \"Odyssai-one <VERSION>\" -srcfolder <dossier> -ov -format UDZO <out>/Odyssai-one-<VERSION>.dmg"
else
  STAGE="$TMP/dmg"
  mkdir -p "$STAGE" "$OUT"
  ditto "$APP" "$STAGE/$(basename "$APP")"
  ln -s /Applications "$STAGE/Applications"
  rm -f "$DMG"
  run hdiutil create -volname "Odyssai-one $VERSION" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
fi

step 6 "Signature du dmg"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] codesign --force --timestamp --sign <identite> <dmg>"
else
  IDENTITIES="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  if grep -qF "\"$IDENTITY\"" <<<"$IDENTITIES"; then
    run codesign --force --timestamp --sign "$IDENTITY" "$DMG"
  elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
    echo "AVERTISSEMENT : identite absente du trousseau : dmg signe ad hoc (essai local)." >&2
    run codesign --force --sign - "$DMG"
  else
    die "identite '$IDENTITY' absente du trousseau : impossible de signer le dmg"
  fi
fi

step 7 "Notarisation du dmg, agrafage et validation"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] soumission du dmg (identifiants masques) ; xcrun stapler staple et xcrun stapler validate <dmg>"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "sautee (--skip-notarize)"
else
  notarize "$DMG" "le dmg"
  run xcrun stapler staple "$DMG"
  run xcrun stapler validate "$DMG"
fi

step 8 "Verification finale (Gatekeeper)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] spctl --assess --type open --context context:primary-signature -v <dmg>"
  say "[dry-run] spctl --assess --type execute -v $APP"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  spctl --assess --type open --context context:primary-signature -v "$DMG" ||
    say "(informatif) Gatekeeper refuse le dmg non notarise"
  spctl --assess --type execute -v "$APP" || say "(informatif) Gatekeeper refuse l'app non notarisee"
else
  spctl --assess --type open --context context:primary-signature -v "$DMG"
  spctl --assess --type execute -v "$APP"
fi

step 9 "Taille et empreinte du dmg"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] du -h <dmg> ; shasum -a 256 <dmg>"
else
  say "taille : $(du -h "$DMG" | cut -f1)"
  shasum -a 256 "$DMG"
fi

step 10 "Resume"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] la ligne OK serait affichee ici"
  exit 0
fi
if [ "$SKIP_NOTARIZE" -eq 1 ]; then
  echo "AVERTISSEMENT : dmg non notarise (--skip-notarize)."
fi
echo "OK -> $DMG (build $BUILD)"
