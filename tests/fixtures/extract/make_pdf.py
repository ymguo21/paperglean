"""Generate a one-page text PDF using standard PDF fonts."""


def make_pdf() -> bytes:
    stream = b"\n".join((
        b"BT /Bold 22 Tf 72 720 Td (A Synthetic Paper) Tj ET",
        b"BT /Bold 16 Tf 72 650 Td (1 Introduction) Tj ET",
        b"BT /Body 11 Tf 72 625 Td (This opening explains why we measure the signal.) Tj ET",
        b"BT /Bold 16 Tf 72 570 Td (2 Results) Tj ET",
        b"BT /Body 11 Tf 72 545 Td (The measurements are consistent across trials.) Tj ET",
        b"BT /Bold 16 Tf 72 490 Td (3 Conclusion) Tj ET",
        b"BT /Body 11 Tf 72 465 Td (The signal can be measured reliably in this setup.) Tj ET",
        b"BT /Bold 16 Tf 72 410 Td (References) Tj ET",
        b"BT /Body 11 Tf 72 385 Td ([1] Example citation.) Tj ET",
    ))
    objects = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        b" /Resources << /Font << /Body 5 0 R /Bold 6 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    )
    document = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(document))
        document.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    crossref = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        document.extend(f"{offset:010} 00000 n \n".encode())
    document.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{crossref}\n%%EOF\n".encode())
    return bytes(document)
