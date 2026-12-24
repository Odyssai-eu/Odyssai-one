#!/usr/bin/env bash
# Assemble the distributable dmg of the app: sign, notarize, staple (app then dmg), verify Gatekeeper.
#
#   scripts/package_dmg.sh [--dry-run] [--app <path>] [--out <folder>] [--skip-notarize]
#
#   --dry-run        prints the ten steps, runs nothing, submits nothing to Apple
#   --app <path>     app to package (default: dist/Odyssai-one.app)
#   --out <folder>   folder for the dmg (default: dist/ ; a relative path starts from the repo root)
#   --skip-notarize  dmg signed but not notarized: local tests only, Gatekeeper will reject it
#
# Variables:
#   CODESIGN_IDENTITY  signing identity (default: Sophie's Developer ID identity)
#   AC_API_KEY_DIR     App Store Connect key folder (default: ~/.appstoreconnect),
#                      with AuthKey_<ID>.p8 and an ids file containing the issuer UUID
#   AC_NOTARY_PROFILE  notarytool keychain profile: used only if the key is absent
#
# The version and build come from the app's Contents/Info.plist, never from the repo's build counter.
# No secret is displayed: neither the key path, nor its identifier, nor the issuer UUID.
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
        echo "--app requires a path" >&2
        exit 2
      fi
      APP="$2"
      shift
      ;;
    --out)
      if [ "$#" -lt 2 ]; then
        echo "--out requires a folder" >&2
        exit 2
      fi
      OUT="$2"
      shift
      ;;
    -h | --help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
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
    echo "FAILED at step $STEP (exit code $rc)" >&2
  fi
}
trap cleanup EXIT

die() {
  echo "ERROR: $*" >&2
  exit 1
}

step() {
  STEP="$1"
  echo "==> $1. $2"
}

say() {
  echo "    $*"
}

# External command without secrets: displayed and executed, or only displayed in --dry-run.
run() {
  if [ "$DRY_RUN" -eq 1 ]; then
    echo "    [dry-run] $*"
    return 0
  fi
  echo "    + $*"
  "$@"
}

# Submission for notarization. Credentials are never displayed. Sets SUB_ID.
notarize() {
  local archive="$1" label="$2" log rc=0 status
  log="$TMP/notary-$(basename "$archive").txt"
  say "submitting $label to Apple, waiting for the verdict (credentials masked)"
  xcrun notarytool submit "$archive" "${NOTARY_ARGS[@]}" --wait 2>&1 | tee "$log" || rc=$?
  SUB_ID="$(sed -n 's/^[[:space:]]*id: *//p' "$log" | head -1)"
  status="$(sed -n 's/^[[:space:]]*status: *//p' "$log" | tail -1)"
  if [ "$rc" -ne 0 ] || [ "$status" != "Accepted" ]; then
    echo "Notarization FAILED for $label: status '${status:-unknown}'" >&2
    if [ -n "$SUB_ID" ]; then
      echo "--- notarytool log $SUB_ID ---" >&2
      xcrun notarytool log "$SUB_ID" "${NOTARY_ARGS[@]}" || true
    fi
    exit 1
  fi
  say "notarisation acceptee : $label (soumission $SUB_ID)"
}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "--dry-run MODE: no command is executed, nothing is submitted to Apple."
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  echo "WARNING: --skip-notarize: dmg not notarized, do not distribute." >&2
  TMP="$(mktemp -d)"
else
  TMP="$(mktemp -d)"
fi

step 1 "Version, build and app signing"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] reads CFBundleShortVersionString and CFBundleVersion from $APP/Contents/Info.plist"
  say "[dry-run] codesign --verify --deep --strict ; rejects an ad hoc signature unless --skip-notarize"
else
  [ -d "$APP" ] || die "app not found: $APP"
  PLIST="$APP/Contents/Info.plist"
  [ -f "$PLIST" ] || die "Info.plist missing in $APP"
  VERSION="$(plutil -extract CFBundleShortVersionString raw -o - "$PLIST")"
  BUILD="$(plutil -extract CFBundleVersion raw -o - "$PLIST")"
  [ -n "$VERSION" ] && [ -n "$BUILD" ] || die "version or build missing from $PLIST"
  codesign --verify --deep --strict "$APP" || die "invalid signature for $APP"
  AUTHORITY="$(codesign -dvv "$APP" 2>&1 || true)"
  if ! grep -q "Authority=Developer ID Application" <<<"$AUTHORITY"; then
    if [ "$SKIP_NOTARIZE" -eq 0 ]; then
      die "$APP is not Developer ID signed (ad hoc signature): not distributable. Rebuild with CODESIGN_IDENTITY, or --skip-notarize for a local test"
    fi
    echo "WARNING: $APP is not Developer ID signed: test dmg only." >&2
  fi
  DMG="$OUT/Odyssai-one-$VERSION.dmg"
  say "version $VERSION, build $BUILD"
fi

step 2 "Notarization credentials"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] AuthKey_<ID>.p8 key and issuer (ids file) in $KEY_DIR, otherwise AC_NOTARY_PROFILE"
  say "[dry-run] without credentials: stop before any submission"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "notarization skipped (--skip-notarize)"
else
  KEY_FILE="$(ls "$KEY_DIR"/AuthKey_*.p8 2>/dev/null | head -1 || true)"
  ISSUER="$(grep -oE '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}' "$KEY_DIR/ids" 2>/dev/null | head -1 || true)"
  if [ -n "$KEY_FILE" ] && [ -n "$ISSUER" ]; then
    KEY_ID="$(basename "$KEY_FILE" .p8)"
    KEY_ID="${KEY_ID#AuthKey_}"
    NOTARY_ARGS=(--key "$KEY_FILE" --key-id "$KEY_ID" --issuer "$ISSUER")
    say "credentials: App Store Connect key from $KEY_DIR"
  elif [ -n "$PROFILE" ]; then
    NOTARY_ARGS=(--keychain-profile "$PROFILE")
    say "credentials: keychain profile AC_NOTARY_PROFILE"
  else
    die "no notarization credentials: place AuthKey_<ID>.p8 and its ids file in $KEY_DIR, or set AC_NOTARY_PROFILE. Nothing was submitted."
  fi
fi

step 3 "Notarization of the app (zip then submission)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] ditto -c -k --keepParent $APP <temp folder>/app.zip"
  say "[dry-run] xcrun notarytool submit <zip> --wait (credentials masked), expected status: Accepted"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "skipped (--skip-notarize)"
else
  ditto -c -k --keepParent "$APP" "$TMP/app.zip"
  notarize "$TMP/app.zip" "the app"
fi

step 4 "Stapling the ticket to the app"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] xcrun stapler staple $APP"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "skipped (--skip-notarize)"
else
  run xcrun stapler staple "$APP"
fi

step 5 "Creating the dmg (app and Applications link)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] temporary folder: copy of the app + Applications link to /Applications"
  say "[dry-run] hdiutil create -volname \"Odyssai-one <VERSION>\" -srcfolder <folder> -ov -format UDZO <out>/Odyssai-one-<VERSION>.dmg"
else
  STAGE="$TMP/dmg"
  mkdir -p "$STAGE" "$OUT"
  ditto "$APP" "$STAGE/$(basename "$APP")"
  ln -s /Applications "$STAGE/Applications"
  rm -f "$DMG"
  run hdiutil create -volname "Odyssai-one $VERSION" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
fi

step 6 "Signing the dmg"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] codesign --force --timestamp --sign <identity> <dmg>"
else
  IDENTITIES="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  if grep -qF "\"$IDENTITY\"" <<<"$IDENTITIES"; then
    run codesign --force --timestamp --sign "$IDENTITY" "$DMG"
  elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
    echo "WARNING: identity missing from keychain: dmg signed ad hoc (local test)." >&2
    run codesign --force --sign - "$DMG"
  else
    die "identity '$IDENTITY' missing from keychain: cannot sign the dmg"
  fi
fi

step 7 "Notarizing the dmg, stapling and validation"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] submitting the dmg (credentials masked); xcrun stapler staple and xcrun stapler validate <dmg>"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  say "skipped (--skip-notarize)"
else
  notarize "$DMG" "the dmg"
  run xcrun stapler staple "$DMG"
  run xcrun stapler validate "$DMG"
fi

step 8 "Final check (Gatekeeper)"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] spctl --assess --type open --context context:primary-signature -v <dmg>"
  say "[dry-run] spctl --assess --type execute -v $APP"
elif [ "$SKIP_NOTARIZE" -eq 1 ]; then
  spctl --assess --type open --context context:primary-signature -v "$DMG" ||
    say "(informational) Gatekeeper rejects the non-notarized dmg"
  spctl --assess --type execute -v "$APP" || say "(informational) Gatekeeper rejects the non-notarized app"
else
  spctl --assess --type open --context context:primary-signature -v "$DMG"
  spctl --assess --type execute -v "$APP"
fi

step 9 "Size and fingerprint of the dmg"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] du -h <dmg> ; shasum -a 256 <dmg>"
else
  say "size: $(du -h "$DMG" | cut -f1)"
  shasum -a 256 "$DMG"
fi

step 10 "Summary"
if [ "$DRY_RUN" -eq 1 ]; then
  say "[dry-run] the OK line would be displayed here"
  exit 0
fi
if [ "$SKIP_NOTARIZE" -eq 1 ]; then
  echo "WARNING: dmg not notarized (--skip-notarize)."
fi
echo "OK -> $DMG (build $BUILD)"
