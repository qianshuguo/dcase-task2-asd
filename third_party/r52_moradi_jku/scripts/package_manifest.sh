#!/usr/bin/env bash
# package_manifest.sh
#
# Prints a manifest of the upload package: file counts, CSV line counts, sizes.
# Useful for confirming the package is complete before sharing.
#
# Usage (from inside github_upload_dcase2026_valid_06277/ or from parent):
#   bash scripts/package_manifest.sh

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "=== Package manifest: $PKG_DIR ==="
echo ""

echo "--- Top-level files ---"
ls -lh "$PKG_DIR"/*.md "$PKG_DIR"/*.txt "$PKG_DIR"/.gitignore 2>/dev/null

echo ""
echo "--- src/ ---"
ls -lh "$PKG_DIR/src/"*.py 2>/dev/null

echo ""
echo "--- submissions/ ---"
for sub in "$PKG_DIR"/submissions/*/; do
  name="$(basename "$sub")"
  cnt=$(ls "$sub"*.csv 2>/dev/null | wc -l)
  sz=$(du -sh "$sub" 2>/dev/null | cut -f1)
  echo "  $name: $cnt CSVs, $sz"
done

echo ""
echo "--- logs/ ---"
ls -lh "$PKG_DIR/logs/" 2>/dev/null || echo "  (empty)"

echo ""
echo "--- docs/ ---"
ls -lh "$PKG_DIR/docs/" 2>/dev/null || echo "  (empty)"

echo ""
echo "--- scripts/ ---"
ls -lh "$PKG_DIR/scripts/" 2>/dev/null

echo ""
echo "--- Total size ---"
du -sh "$PKG_DIR"
