"""Hash a PNG's image data, so that two copies can be compared after one gained chunks.

A file transfer can add an ancillary chunk to a PNG (the copy to patrick adds caBX,
a provenance record), which changes the file's checksum but not its pixels. For each
PNG this prints the file's sha256, the sha256 of its image and its chunk types. The
image hash covers the IHDR, PLTE and tRNS payloads (when present) and the
decompressed IDAT stream, so two files with the same image hash hold the same pixels.

Usage
-----
python3 -I -B png_image_sha.py PNG [PNG ...]

Parameters
----------
PNG : str
    PNG files to hash.

Returns
-------
None
    Prints one line per file: the file's sha256, the image sha256, the chunk types in
    file order (a run of one type as ``IDATx45``) and the path.
"""
import hashlib
import struct
import sys
import zlib

#: The 8-byte signature that starts every PNG file.
SIGNATURE = b"\x89PNG\r\n\x1a\n"
#: Chunks whose payloads decide the pixels, besides IDAT.
PIXEL_CHUNKS = ("IHDR", "PLTE", "tRNS")


def png_chunks(data):
    """Split a PNG file's bytes into its chunks.

    Parameters
    ----------
    data : bytes
        The whole PNG file.

    Returns
    -------
    list of tuple
        (type, payload) for each chunk in file order, type as str and payload as bytes.
    """
    if data[:8] != SIGNATURE:
        raise ValueError("not a PNG file")
    out, off = [], 8
    while off < len(data):
        if off + 8 > len(data):
            raise ValueError("truncated chunk header at byte %d" % off)
        n, typ = struct.unpack(">I4s", data[off:off + 8])
        out.append((typ.decode("latin-1"), data[off + 8:off + 8 + n]))
        off += 12 + n
    return out


def image_sha(path):
    """Hash a PNG file and the image it holds.

    Parameters
    ----------
    path : str
        PNG file.

    Returns
    -------
    file_sha : str
        sha256 of the whole file.
    image_sha : str
        sha256 of the IHDR, PLTE and tRNS payloads, in that order and when present,
        followed by the decompressed IDAT stream.
    types : list of str
        Chunk types in file order.
    """
    with open(path, "rb") as f:
        data = f.read()
    chunks = png_chunks(data)
    h = hashlib.sha256()
    for name in PIXEL_CHUNKS:
        for t, p in chunks:
            if t == name:
                h.update(name.encode("ascii") + p)
    h.update(zlib.decompress(b"".join(p for t, p in chunks if t == "IDAT")))
    return hashlib.sha256(data).hexdigest(), h.hexdigest(), [t for t, _ in chunks]


def runs(types):
    """Write a list of chunk types compactly.

    Parameters
    ----------
    types : list of str
        Chunk types in file order.

    Returns
    -------
    str
        The types joined by spaces, a run of k > 1 of one type written as ``TYPExk``.
    """
    out = []
    for t in types:
        if out and out[-1][0] == t:
            out[-1][1] += 1
        else:
            out.append([t, 1])
    return " ".join(t if k == 1 else "%sx%d" % (t, k) for t, k in out)


def main(argv=None):
    """Print the file and image hashes of each PNG named on the command line.

    Parameters
    ----------
    argv : list of str, optional
        PNG paths; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Prints one line per file.
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        sys.exit(__doc__)
    for p in argv:
        fs, im, types = image_sha(p)
        print("file %s  image %s  %s  %s" % (fs, im, runs(types), p))


if __name__ == "__main__":
    main()
