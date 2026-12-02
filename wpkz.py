"""WPKZ -> WPK3 unpacker (reverse-engineered from aud_RS4.wpk + wpkz_1.pool).

Pack:  <4s WPKZ> ver, total_unpacked, 0, n_blocks, pool_id, name_len, 0 | pool name | n x <6I (usize,csize,offset,0,kind,extra)>
Block offsets are absolute file offsets; a block that does not fit inside the pack lives in the pool file.
kind: bits0-7 codec (0 raw, 1 zlib, 3 zstd) | bits8-15 filter | higher bits: flags (ignored)
filter 0 none | 1 byte-transpose, stride=extra | 2 transpose + byte delta | 3 (see unfilter3) | 4 int16 planes + delta
       5 16bpp texture tiles (4 sub-streams: tags, colours, 2-bit indices, raw tiles); kind bits 24-31 = pixel format
(Verified against the game's loader, libwmmt.so wz/wpk code.)
kind bit 16 = block is in the pool file. Texture-codec blocks (filter 5) are untiled per block, extra = width; plain blocks are raster.
"""
import struct, zlib, os
try:
    import zstandard as _zstd
    _Z = _zstd.ZstdDecompressor()
    def _zstd_dec(b): return _Z.decompressobj().decompress(b)
except ImportError:                                   # fallback: libzstd through ctypes
    import ctypes, ctypes.util
    _lib = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
    _lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
    _lib.ZSTD_decompress.restype = ctypes.c_size_t
    def _zstd_dec(b):
        n = _lib.ZSTD_getFrameContentSize(b, len(b)); o = ctypes.create_string_buffer(n)
        r = _lib.ZSTD_decompress(o, n, b, len(b))
        if r != n: raise ValueError("zstd error")
        return o.raw
import numpy as np

class WpkzError(Exception): pass

def _inflate(b):
    if b[:4] == b"\x28\xb5\x2f\xfd": return _zstd_dec(b)
    if b[:1] == b"x": return zlib.decompress(b)
    raise WpkzError("unknown stream type %r" % b[:4])

def _codec(raw, lo):
    if lo == 0: return raw
    if lo == 1: return zlib.decompress(raw)
    if lo == 3: return _zstd_dec(raw)
    raise WpkzError("unknown codec %d" % lo)

# Channel layouts of the three 16bpp texture formats (kind bits 24-31): (shift, width) per channel.
# Taken from the game's own table (libwmmt.so); fmt 0 = RGB565, 1 = ARGB4444, 2 = RGBA5551.
_CH = {0: ((11, 5), (5, 6), (0, 5)),
       1: ((12, 4), (8, 4), (4, 4), (0, 4)),
       2: ((11, 5), (6, 5), (1, 5), (0, 1))}

def _mix(fmt, a, b, wa, wb, div, res):
    """colour predicted from two palette colours, plus a stored per-channel residual (all arithmetic modulo the
    channel width) -- exactly the game's routine."""
    out = 0
    for sh, wd in _CH[fmt]:
        m = (1 << wd) - 1
        x = (((a >> sh) & m) * wa + ((b >> sh) & m) * wb + 1) // div
        out |= ((x + ((res >> sh) & m)) & m) << sh
    return out

def _texture(raw, usize, fmt=0):
    if fmt not in _CH: raise WpkzError("unknown texture format %d" % fmt)
    sz = struct.unpack_from("<4I", raw, 0); p = 16; S = []
    for s in sz:
        n = s & 0x7fffffff; chunk = raw[p:p + n]; p += n
        S.append(chunk if (s & 0x80000000) else (_inflate(chunk) if n else b""))
    tags, s1, s2, s3 = S
    if len(tags) * 32 != usize: raise WpkzError("texture block tile count mismatch")
    out = np.zeros((len(tags), 16), "<u2"); p1 = p2 = p3 = 0
    for u, tg in enumerate(tags):
        n, mode = tg & 31, (tg >> 5) & 3
        if n > 16 or mode == 3 or (mode and n not in (3, 4)) or (mode == 2 and n != 3):
            raise WpkzError("bad texture tile tag %d" % tg)
        if n >= 5:                                            # raw 32-byte tile
            out[u] = np.frombuffer(s3, "<u2", 16, p3); p3 += 32; continue
        pal = list(struct.unpack_from("<%dH" % n, s1, p1)) + [0] * (4 - n); p1 += 2 * n
        if mode == 1:                                         # colours 2 (and 3) = predicted from 0/1 + residual
            pal[2] = _mix(fmt, pal[0], pal[1], 2, 1, 3, pal[2])
            if n == 4: pal[3] = _mix(fmt, pal[0], pal[1], 1, 2, 3, pal[3])
        elif mode == 2:
            pal[2] = _mix(fmt, pal[0], pal[1], 1, 1, 2, pal[2])
        if n < 2: out[u] = pal[0]; continue                   # solid tile (n = 0 -> zeros)
        w = struct.unpack_from("<I", s2, p2)[0]; p2 += 4
        out[u] = [pal[(w >> (2 * q)) & 3] for q in range(16)]
    if (p1, p2, p3) != (len(s1), len(s2), len(s3)): raise WpkzError("texture block stream size mismatch")
    return out.tobytes()

def unfilter(d, filt, extra):
    if filt == 0: return d
    if filt in (1, 2, 3):
        n = len(d) // extra
        a = np.frombuffer(d, np.uint8, n * extra).reshape(extra, n).T
        if filt == 2: a = np.cumsum(a, axis=0, dtype=np.uint64).astype(np.uint8)
        if filt == 3:                                  # rows (one record each) are u32-wise deltas of the row before
            w = np.ascontiguousarray(a).view("<u4")
            a = np.cumsum(w, axis=0, dtype=np.uint64).astype("<u4").view(np.uint8)
        return a.tobytes() + d[n * extra:]
    if filt == 4:
        n = len(d) // 2
        lo = np.frombuffer(d, np.uint8, n).astype(np.uint16); hi = np.frombuffer(d, np.uint8, n, n).astype(np.uint16)
        return (np.cumsum(lo | (hi << 8), dtype=np.uint64).astype("<u2")).tobytes() + d[2 * n:]
    raise WpkzError("unknown filter %d" % filt)

def _untile_block(tiles, width):
    """texture-codec blocks come out as 4x4 tiles, one band of tiles per 4 pixel rows; the game untiles them while
    decoding (extra = texture width). Plain blocks already hold raster rows and are NOT touched."""
    px = np.frombuffer(tiles, "<u2")
    bands = len(px) // (4 * width)
    return px.reshape(bands, width // 4, 4, 4).transpose(0, 2, 1, 3).reshape(-1).tobytes()

def find_pool(path):
    """the pool a WPKZ pack points at: the name in its header (relative to the pack), else any *.pool in the pack's
    folder or the one above whose id matches (people rename them, e.g. wpkz_1.pool)"""
    with open(path, "rb") as fh: d = fh.read(0x30)
    pool_id, nlen = struct.unpack_from("<II", d, 0x14)
    if pool_id == 0: return None                      # self-contained pack (e.g. made by repack): no pool needed
    name = d[0x20:0x20 + nlen].split(b"\0")[0].decode("latin1")
    here = os.path.dirname(os.path.abspath(path))
    cand = [os.path.join(here, name)]
    for folder in (here, os.path.dirname(here)):
        try: cand += [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".pool")]
        except OSError: pass
    for c in cand:
        try:
            with open(c, "rb") as fh:
                h = fh.read(12)
            if h[:4] == b"WPZP" and struct.unpack_from("<I", h, 8)[0] == pool_id: return c
        except OSError: pass
    raise WpkzError("its pool file (%s, id %08x) was not found next to the pack or one folder up" % (name, pool_id))

def _header(d):
    if len(d) < 0x20 or d[:4] != b"WPKZ": raise WpkzError("not a WPKZ pack")
    magic, ver, total, n, pool_id, nlen, _ = struct.unpack_from("<4sIQIIII", d, 0)
    if ver not in (1, 2): raise WpkzError("unsupported WPKZ version %d" % ver)
    if ver == 1: raise WpkzError("WPKZ version 1 (fixed-size blocks) is not supported")
    if nlen > 0x400 or (pool_id == 0) != (nlen == 0): raise WpkzError("bad pool name/id in header")
    tab = 0x20 + ((nlen + 7) & ~7)
    if tab + 24 * n > len(d): raise WpkzError("block table runs past the end of the file")
    name = d[0x20:0x20 + nlen].split(b"\0")[0].decode("latin1")
    T = []
    for i in range(n):
        u, c, olo, ohi, kind, extra = struct.unpack_from("<6I", d, tab + 24 * i)
        T.append((u, c, olo | (ohi << 32), kind, extra))
    return total, pool_id, name, tab + 24 * n, T

def check(path):
    """the game's own acceptance rules for a WPKZ pack (read from libwmmt.so); returns a list of problems"""
    with open(path, "rb") as fh: d = fh.read()
    bad = []
    try: total, pool_id, name, tend, T = _header(d)
    except WpkzError as ex: return [str(ex)]
    acc = 0
    for i, (u, c, o, kind, extra) in enumerate(T):
        codec, filt, flag, fmt, ex = kind & 0xff, (kind >> 8) & 0xff, (kind >> 16) & 1, kind >> 24, extra & 0xffff
        why = None
        if not 1 <= u <= 0x10000: why = "usize outside 1..65536"
        elif not 1 <= c <= 0x12000: why = "csize outside 1..0x12000"
        elif codec > 3 or filt > 5: why = "codec/filter out of range"
        elif c != u and codec == 0: why = "raw block with csize != usize"
        elif (codec == 2) != (filt == 5): why = "texture codec and filter 5 must go together"
        elif filt in (1, 2, 3) and ex == 0: why = "filter needs a stride"
        elif filt == 3 and ex % 4: why = "filter 3 stride not a multiple of 4"
        elif filt == 5 and (fmt > 2 or ex == 0 or ex % 4 or u % (ex * 8)): why = "bad texture block (format/width/size)"
        elif flag and pool_id == 0: why = "pool block but the pack has no pool"
        elif not flag and (o < tend or o + c > len(d)): why = "block outside the file"
        if why: bad.append("block %d: %s" % (i, why))
        acc += u
    if acc != total: bad.append("block sizes add up to %d, header says %d" % (acc, total))
    return bad

def unpack(path, pool_path=None):
    with open(path, "rb") as fh: d = fh.read()
    total, pool_id, pool_name, tend, T = _header(d)
    pf = None; out = bytearray()
    try:
        for u, c, o, kind, extra in T:
            if not (kind >> 16) & 1:                      # bit 16 = block lives in the pool, else in this file
                if o + c > len(d): raise WpkzError("block runs past the end of the file")
                raw = d[o:o + c]
            else:
                if pf is None:
                    pp = pool_path or os.path.join(os.path.dirname(os.path.abspath(path)), pool_name)
                    pf = open(pp, "rb")
                    h = pf.read(12)
                    if h[:4] != b"WPZP" or struct.unpack_from("<I", h, 8)[0] != pool_id:
                        raise WpkzError("pool %s does not belong to this pack" % pp)
                pf.seek(o); raw = pf.read(c)
            lo, filt = kind & 0xff, (kind >> 8) & 0xff
            if filt == 5: b = _untile_block(_texture(raw, u, (kind >> 24) & 0xff), extra & 0xffff)
            else: b = unfilter(_codec(raw, lo), filt, extra & 0xffff)
            if len(b) != u: raise WpkzError("block size %d != %d" % (len(b), u))
            out += b
    finally:
        if pf: pf.close()
    if len(out) != total: raise WpkzError("total size mismatch")
    return bytes(out)

def pack(wpk3, level=19):
    """WPK3 bytes -> a self-contained WPKZ pack (no pool). Plain blocks only (zstd, or stored when that does not
    help): every texture stays raster, every buffer unfiltered. Identical blocks are stored once."""
    try: import zstandard
    except ImportError: raise WpkzError("repacking needs `pip install zstandard`")
    cctx = zstandard.ZstdCompressor(level=level)
    n = (len(wpk3) + 0xffff) // 0x10000
    if not n: raise WpkzError("nothing to pack")
    tab = 0x20; data = bytearray(); seen = {}; rows = []
    base = tab + 24 * n
    for i in range(n):
        blk = bytes(wpk3[i * 0x10000:(i + 1) * 0x10000])
        z = cctx.compress(blk)
        if len(z) >= len(blk): z, codec = blk, 0
        else: codec = 3
        key = (codec, z)
        if key not in seen:
            seen[key] = base + len(data); data += z
        rows.append((len(blk), len(z), seen[key], 0, codec, 0))
    head = struct.pack("<4sIQIIII", b"WPKZ", 2, len(wpk3), n, 0, 0, 0)
    return head + b"".join(struct.pack("<6I", u, c, o & 0xffffffff, o >> 32, k, x) for u, c, o, _, k, x in rows) + bytes(data)

def repack(wpk3_path, out_path, level=19):
    with open(wpk3_path, "rb") as fh: b = fh.read()
    if b[:4] != b"WPK3": raise WpkzError("input is not a WPK3 pack")
    z = pack(b, level)
    with open(out_path, "wb") as fh: fh.write(z)
    bad = check(out_path)
    if bad: raise WpkzError("repacked file fails the loader rules: " + "; ".join(bad[:3]))
    return len(z)

if __name__ == "__main__":
    import sys
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "unpack":
        open(a[2], "wb").write(unpack(a[1], a[3] if len(a) > 3 else None)); print("wrote", a[2])
    elif len(a) == 3 and a[0] == "pack":
        print("wrote", a[2], repack(a[1], a[2]), "bytes")
    elif len(a) == 2 and a[0] == "check":
        r = check(a[1]); print("OK: the game's loader rules are satisfied" if not r else "\n".join(r))
    else:
        print("usage: wpkz.py unpack <pack.wpk> <out.wpk3> [pool]\n       wpkz.py pack <in.wpk3> <out.wpk>\n       wpkz.py check <pack.wpk>")
