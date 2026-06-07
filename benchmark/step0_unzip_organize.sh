#!/bin/bash
# ===========================================================================
# Step 0: Unzip and organize Mayo data on E: drive
# ===========================================================================
# Extracts all remaining .zip files and flattens nested directories.
# Safe to re-run — skips already-extracted data.

set -e
E_ROOT="/mnt/e/Mayo_Grand_Challenge_dataset/Patient_Data/Training_Projection_Data"

# ---- Remount E: drive ----
umount /mnt/e 2>/dev/null || true
sleep 1
mount -t drvfs E: /mnt/e 2>/dev/null || true
if ! ls "$E_ROOT" >/dev/null 2>&1; then
    echo "ERROR: Cannot access E: drive at $E_ROOT"
    echo "Make sure the USB drive is connected and not in sleep mode."
    exit 1
fi

echo "=== Step 0: Unzip & Organize ==="
echo "Root: $E_ROOT"
echo ""

# ---- Delete macOS metadata ----
echo "[1/5] Cleaning macOS metadata..."
find "$E_ROOT/../.." -maxdepth 5 -name "._*" -delete 2>/dev/null || true
find "$E_ROOT/../.." -maxdepth 5 -name ".DS_Store" -delete 2>/dev/null || true

# ---- Flatten existing nesting ----
echo "[2/5] Flattening nested directories..."
for P in "$E_ROOT"/L*/; do
    [ -d "$P" ] || continue
    BN=$(basename "$P")

    # Lxxx/Lxxx/ → Lxxx/
    if [ -d "$P/$BN" ]; then
        echo "  Flatten: $BN/$BN/ → $BN/"
        for item in "$P/$BN"/*; do
            [ -e "$item" ] || continue
            dest="$P/$(basename "$item")"
            [ -e "$dest" ] && rm -rf "$dest" 2>/dev/null || true
            mv "$item" "$dest" 2>/dev/null || true
        done
        rmdir "$P/$BN" 2>/dev/null || true
    fi

    # DICOM-CT-PD_*/DICOM-CT-PD_*/ → DICOM-CT-PD_*/
    for SD in "$P"/DICOM-CT-PD_*/; do
        [ -d "$SD" ] || continue
        SN=$(basename "$SD")
        if [ -d "$SD/$SN" ]; then
            echo "  Flatten: $BN/$SN/$SN/ → $BN/$SN/"
            for item in "$SD/$SN"/*; do
                [ -e "$item" ] || continue
                dest="$SD/$(basename "$item")"
                [ -e "$dest" ] && rm -rf "$dest" 2>/dev/null || true
                mv "$item" "$dest" 2>/dev/null || true
            done
            rmdir "$SD/$SN" 2>/dev/null || true
        fi
    done
done

# ---- Unzip top-level patient zips ----
echo "[3/5] Unzipping top-level patient zips (L067.zip, L096.zip, etc.)..."
for Z in "$E_ROOT"/*.zip; do
    [ -f "$Z" ] || continue
    ZN=$(basename "$Z" .zip)
    ZD=$(dirname "$Z")
    case "$ZN" in ._*) rm -f "$Z"; continue ;; esac

    # Skip if already extracted
    if [ -d "$ZD/$ZN" ] && ls "$ZD/$ZN"/*.dcm >/dev/null 2>&1; then
        echo "  SKIP: $ZN (already has DICOM)"
        rm -f "$Z"
        continue
    fi

    echo "  UNZIP: $ZN.zip"
    if unzip -o -q "$Z" -d "$ZD" 2>/dev/null; then
        rm -f "$Z"
        echo "    OK"
    else
        echo "    FAIL — will retry later"
    fi
done

# ---- Unzip DICOM-CT-PD zips inside patient folders ----
echo "[4/5] Unzipping DICOM-CT-PD zips inside patient folders..."
for P in "$E_ROOT"/L*/; do
    [ -d "$P" ] || continue
    BN=$(basename "$P")

    for Z in "$P"/*.zip; do
        [ -f "$Z" ] || continue
        ZN=$(basename "$Z" .zip)
        case "$ZN" in ._*) rm -f "$Z"; continue ;; esac

        # Check if DICOM already present
        if [ -d "$P/$ZN" ] && ls "$P/$ZN"/*.dcm >/dev/null 2>&1; then
            echo "  $BN/$ZN: already has DICOM, deleting zip"
            rm -f "$Z"
            continue
        fi

        echo "  UNZIP: $BN/$ZN.zip"
        if unzip -o -q "$Z" -d "$P" 2>/dev/null; then
            rm -f "$Z"
            echo "    OK"
        else
            echo "    FAIL — retry later"
        fi
    done
done

# ---- Final flatten ----
echo "[5/5] Final flatten pass..."
for P in "$E_ROOT"/L*/; do
    [ -d "$P" ] || continue
    BN=$(basename "$P")
    if [ -d "$P/$BN" ]; then
        echo "  Flatten: $BN/$BN/"
        for item in "$P/$BN"/*; do
            [ -e "$item" ] || continue
            dest="$P/$(basename "$item")"
            [ -e "$dest" ] && rm -rf "$dest" 2>/dev/null || true
            mv "$item" "$dest" 2>/dev/null || true
        done
        rmdir "$P/$BN" 2>/dev/null || true
    fi
    for SD in "$P"/DICOM-CT-PD_*/; do
        [ -d "$SD" ] || continue
        SN=$(basename "$SD")
        if [ -d "$SD/$SN" ]; then
            echo "  Flatten: $BN/$SN/$SN/"
            for item in "$SD/$SN"/*; do
                [ -e "$item" ] || continue
                dest="$SD/$(basename "$item")"
                [ -e "$dest" ] && rm -rf "$dest" 2>/dev/null || true
                mv "$item" "$dest" 2>/dev/null || true
            done
            rmdir "$SD/$SN" 2>/dev/null || true
        fi
    done
done

# ---- Summary ----
echo ""
echo "=== FINAL STATUS ==="
for P in "$E_ROOT"/L*/; do
    [ -d "$P" ] || continue
    BN=$(basename "$P")
    FD=$(find "$P" -path "*/DICOM-CT-PD_FD/*.dcm" 2>/dev/null | wc -l)
    QD=$(find "$P" -path "*/DICOM-CT-PD_QD/*.dcm" 2>/dev/null | wc -l)
    ZP=$(find "$P" -maxdepth 2 -name "*.zip" 2>/dev/null | wc -l)
    echo "  $BN:  FD=$FD dcm  QD=$QD dcm  zips=$ZP"
done

echo ""
echo "Expected structure after:"
echo "  E:/Mayo_Grand_Challenge_dataset/Patient_Data/Training_Projection_Data/"
echo "    L067/DICOM-CT-PD_FD/*.dcm"
echo "    L096/DICOM-CT-PD_FD/*.dcm"
echo "    ..."
echo ""
echo "DONE. If any zips remain, re-run this script (USB drives need multiple passes)."
