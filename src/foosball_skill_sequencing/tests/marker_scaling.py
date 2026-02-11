
from pathlib import Path
from pypdf import PdfReader, PdfWriter, Transformation



version = "_v4"
folder_path = "\\\\tsclient\\_home_penny_Documents_Masterthesis\\Pruefstand_Tischkicker\\Uebergabe\\Barcodes\\prints\\"
folder_path_data = "C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\data\\calibration_base\\barcode_patterns\\"

# Ziel: Breite: 96mm, Höhe: 77,6mm
# v2.PDF: Breite: 74.75mm, Höhe: 93mm

if version == "_v3":
    IN_PDF = Path(folder_path + "pattern_final_print_scaled_wh_v2.pdf")
    SY = 9.64 / 9.3
    SX = 7.475 / 7.76

if version == "_v4":
    IN_PDF = Path(folder_path + "pattern_final_print_scaled_wh_v3.pdf")
    SY = 96.4 / 111.5
    SX = 77.6 / 82.3

OUT_PDF = Path(folder_path + "pattern_final_print_scaled_wh" + version + ".pdf")


A4_W = 595.275590551  # 210mm
A4_H = 841.88976378   # 297mm


def main() -> None:
    if not IN_PDF.exists():
        raise FileNotFoundError(f"PDF nicht gefunden: {IN_PDF.resolve()}")

    reader = PdfReader(str(IN_PDF))
    writer = PdfWriter()

    for page in reader.pages:
        # Original-Seitengröße (in pt)
        w = float(page.mediabox.width)
        h = float(page.mediabox.height)

        # Skalierte Content-Größe
        w_s = w * SX
        h_s = h * SY

        # Zentrieren auf A4 (empfohlen). Für "oben-links" einfach tx=0, ty=A4_H-h_s
        tx = (A4_W - w_s) / 2.0
        ty = (A4_H - h_s) / 2.0

        # Neue A4-Seite
        new_page = writer.add_blank_page(width=A4_W, height=A4_H)

        # Transformation: zuerst skalieren, dann verschieben
        t = Transformation().scale(SX, SY).translate(tx, ty)

        # Kopie der Seite transformieren und in A4 einbetten
        page.add_transformation(t)
        new_page.merge_page(page)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PDF, "wb") as f:
        writer.write(f)

    print("Wrote:", OUT_PDF.resolve())
    print(f"SX={SX:.12g}, SY={SY:.12g}")


if __name__ == "__main__":
    main()