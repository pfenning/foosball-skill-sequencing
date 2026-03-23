import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1) HARTE PFADE ANPASSEN
# ============================================================
INPUT_PATH = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration_base\2026-02-12_12-18-54_min_ballTopLeft\raw_chunks\chunk_0000.npy"   # <- hier deinen Chunk eintragen
OUTPUT_DIR = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration_base\2026-02-12_12-18-54_min_ballTopLeft\chunk_test_output"
FRAME_INDEX = 0   # welches Frame aus dem Chunk visualisiert werden soll


# ============================================================
# 2) HILFSFUNKTIONEN
# ============================================================
def describe_array(arr: np.ndarray, name: str = "array") -> None:
    print(f"\n--- Beschreibung: {name} ---")
    print(f"Typ:           {type(arr)}")
    print(f"dtype:         {arr.dtype}")
    print(f"shape:         {arr.shape}")
    print(f"ndim:          {arr.ndim}")
    print(f"size:          {arr.size}")
    print(f"min:           {np.min(arr)}")
    print(f"max:           {np.max(arr)}")
    print(f"mean:          {np.mean(arr):.3f}")


def guess_saved_pixel_format(arr: np.ndarray) -> str:
    """
    Heuristische Einschätzung des gespeicherten Formats anhand der Array-Struktur.
    Das ist KEIN sicherer Rückschluss auf das ursprüngliche Kamerapixelformat,
    aber meist ausreichend für die Praxis.
    """
    if not isinstance(arr, np.ndarray):
        return "Unbekannt (kein numpy-Array)"

    if arr.ndim == 2:
        # Ein einzelnes Graustufenbild
        if arr.dtype == np.uint8:
            return "Sehr wahrscheinlich Mono8 / Graustufenbild"
        return "Wahrscheinlich monochromes Einzelbild (nicht zwingend Mono8)"

    if arr.ndim == 3:
        # Entweder (N,H,W) ODER (H,W,C)
        if arr.shape[-1] in (3, 4):
            if arr.shape[-1] == 3:
                return "Wahrscheinlich Farbbild mit 3 Kanälen (RGB/BGR-artig)"
            if arr.shape[-1] == 4:
                return "Wahrscheinlich Farbbild mit 4 Kanälen (RGBA/BGRA-artig)"
        else:
            return "Wahrscheinlich Chunk aus mehreren monochromen Frames: (N,H,W)"

    if arr.ndim == 4:
        # Typisch: (N,H,W,C)
        if arr.shape[-1] == 3:
            return "Wahrscheinlich Chunk aus Farbbildern mit 3 Kanälen: (N,H,W,3)"
        if arr.shape[-1] == 4:
            return "Wahrscheinlich Chunk aus Farbbildern mit 4 Kanälen: (N,H,W,4)"
        return "4D-Array, aber Kanaldimension unklar"

    return "Format nicht eindeutig interpretierbar"


def extract_frame(arr: np.ndarray, frame_index: int = 0) -> np.ndarray:
    """
    Extrahiert ein einzelnes Frame aus dem geladenen Chunk.
    Unterstützt:
      - (H,W)
      - (N,H,W)
      - (H,W,3/4)
      - (N,H,W,3/4)
    """
    if arr.ndim == 2:
        return arr

    if arr.ndim == 3:
        # Fall A: (H,W,C)
        if arr.shape[-1] in (3, 4):
            return arr
        # Fall B: (N,H,W)
        if frame_index < 0 or frame_index >= arr.shape[0]:
            raise IndexError(f"FRAME_INDEX={frame_index} liegt außerhalb des Bereichs 0..{arr.shape[0]-1}")
        return arr[frame_index]

    if arr.ndim == 4:
        if frame_index < 0 or frame_index >= arr.shape[0]:
            raise IndexError(f"FRAME_INDEX={frame_index} liegt außerhalb des Bereichs 0..{arr.shape[0]-1}")
        return arr[frame_index]

    raise ValueError(f"Nicht unterstützte Array-Dimension: {arr.ndim}")


def normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Normiert ein Bild robust auf uint8 [0,255], falls es noch nicht uint8 ist.
    """
    if img.dtype == np.uint8:
        return img

    img = img.astype(np.float32)

    min_val = np.min(img)
    max_val = np.max(img)

    if max_val == min_val:
        return np.zeros_like(img, dtype=np.uint8)

    img_norm = (img - min_val) / (max_val - min_val)
    img_u8 = (img_norm * 255.0).clip(0, 255).astype(np.uint8)
    return img_u8


def to_pseudo_rgb(frame: np.ndarray) -> np.ndarray:
    """
    Wandelt ein Frame in ein darstellbares RGB-Bild um.
    - Graubild (H,W)      -> (H,W,3) durch Kanalduplikation
    - RGB/BGR-artig (H,W,3) -> unverändert zurück
    - RGBA (H,W,4)        -> Alpha wird verworfen
    """
    if frame.ndim != 2 and frame.ndim != 3:
        raise ValueError(f"Unerwartete Frame-Dimension: {frame.ndim}")

    frame_u8 = normalize_to_uint8(frame)

    if frame_u8.ndim == 2:
        rgb = np.stack([frame_u8, frame_u8, frame_u8], axis=-1)
        return rgb

    if frame_u8.ndim == 3:
        if frame_u8.shape[-1] == 3:
            return frame_u8
        if frame_u8.shape[-1] == 4:
            return frame_u8[..., :3]

    raise ValueError(f"Frame konnte nicht in RGB überführt werden. shape={frame.shape}")


def save_comparison_plot(gray_or_input_frame: np.ndarray, pseudo_rgb: np.ndarray, out_path: Path) -> None:
    """
    Speichert eine Vergleichsgrafik:
    links Originaldarstellung, rechts Pseudo-RGB.
    """
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    if gray_or_input_frame.ndim == 2:
        plt.imshow(gray_or_input_frame, cmap="gray")
        plt.title("Originalframe (Graustufe)")
    elif gray_or_input_frame.ndim == 3 and gray_or_input_frame.shape[-1] in (3, 4):
        if gray_or_input_frame.shape[-1] == 4:
            plt.imshow(gray_or_input_frame[..., :3])
        else:
            plt.imshow(gray_or_input_frame)
        plt.title("Originalframe")
    else:
        plt.imshow(np.squeeze(gray_or_input_frame), cmap="gray")
        plt.title("Originalframe")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(pseudo_rgb)
    plt.title("Pseudo-RGB")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# ============================================================
# 3) CHUNK LADEN
# ============================================================
def load_chunk(path: str):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Datei nicht gefunden: {path}")

    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path, allow_pickle=True)
        return arr, None

    if suffix == ".npz":
        npz_file = np.load(path, allow_pickle=True)
        keys = list(npz_file.keys())

        print("\n--- NPZ-Inhalt ---")
        print("Gefundene Keys:", keys)

        if len(keys) == 0:
            raise ValueError("NPZ-Datei enthält keine Arrays.")

        # Falls mehrere Arrays enthalten sind, wird zunächst das erste benutzt
        first_key = keys[0]
        arr = npz_file[first_key]
        return arr, keys

    raise ValueError(f"Nicht unterstütztes Dateiformat: {suffix}. Erwartet: .npy oder .npz")


# ============================================================
# 4) HAUPTPROGRAMM
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_dir = Path(OUTPUT_DIR)

    arr, npz_keys = load_chunk(INPUT_PATH)

    describe_array(arr, "geladener Chunk")

    guessed_format = guess_saved_pixel_format(arr)
    print(f"\nHeuristische Format-Einschätzung: {guessed_format}")

    frame = extract_frame(arr, FRAME_INDEX)
    describe_array(frame, f"extrahiertes Frame (Index {FRAME_INDEX})")

    pseudo_rgb = to_pseudo_rgb(frame)
    describe_array(pseudo_rgb, "Pseudo-RGB-Frame")

    # Einzelbilder speichern
    out_frame_png = output_dir / "frame_original.png"
    out_rgb_png = output_dir / "frame_pseudo_rgb.png"
    out_compare_png = output_dir / "comparison_original_vs_pseudo_rgb.png"

    # Original speichern
    plt.figure(figsize=(6, 6))
    if frame.ndim == 2:
        plt.imshow(frame, cmap="gray")
        plt.title("Originalframe (Graustufe)")
    elif frame.ndim == 3 and frame.shape[-1] in (3, 4):
        plt.imshow(frame[..., :3] if frame.shape[-1] == 4 else frame)
        plt.title("Originalframe")
    else:
        plt.imshow(np.squeeze(frame), cmap="gray")
        plt.title("Originalframe")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_frame_png, dpi=200, bbox_inches="tight")
    plt.close()

    # Pseudo-RGB speichern
    plt.figure(figsize=(6, 6))
    plt.imshow(pseudo_rgb)
    plt.title("Pseudo-RGB")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_rgb_png, dpi=200, bbox_inches="tight")
    plt.close()

    # Vergleich speichern
    save_comparison_plot(frame, pseudo_rgb, out_compare_png)

    print("\n--- Dateien geschrieben ---")
    print(f"Originalbild:   {out_frame_png}")
    print(f"Pseudo-RGB:     {out_rgb_png}")
    print(f"Vergleich:      {out_compare_png}")

    print("\nFazit:")
    print(f"- Gespeicherte Struktur: {arr.shape}, dtype={arr.dtype}")
    print(f"- Einschätzung: {guessed_format}")

    if frame.ndim == 2:
        print("- Das extrahierte Frame ist 2D. Das spricht stark für ein monochromes Bild.")
        if frame.dtype == np.uint8:
            print("- In Kombination mit uint8 ist das sehr konsistent mit Mono8.")
    elif frame.ndim == 3 and frame.shape[-1] == 3:
        print("- Das extrahierte Frame hat bereits 3 Kanäle.")
    elif frame.ndim == 3 and frame.shape[-1] == 4:
        print("- Das extrahierte Frame hat 4 Kanäle; Alpha wurde für Pseudo-RGB verworfen.")

    print("\nHinweis:")
    print("Ohne Metadaten kann das ursprüngliche Kamera-Pixelformat nicht absolut sicher rekonstruiert werden.")
    print("Ein 2D-uint8-Frame ist jedoch ein sehr starkes Indiz für gespeicherte Mono8-Daten.")


if __name__ == "__main__":
    main()