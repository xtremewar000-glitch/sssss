"""WPKZ expansion. Synthetic packs (no pool needed) cover every codec/filter; the real aud_RS4 pack runs only when
VPK_WPKZ_SAMPLE=<pack> and VPK_WPKZ_POOL=<pool> are set (the pool is ~200 MB and not shipped)."""
import os, struct, sys, tempfile, unittest, zlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import wpkz, wpk_edit as E

try:
    import zstandard
    zc = lambda b: zstandard.ZstdCompressor().compress(b)
except ImportError:
    zc = None


def pack_blocks(blocks, pool_id=0x1234):
    """blocks: (raw_bytes, usize, kind, extra) -> a WPKZ file with every block inside it"""
    n = len(blocks); data = bytearray(); table = []
    base = 0x30 + 24 * n
    for raw, u, kind, extra in blocks:
        table.append((u, len(raw), base + len(data), 0, kind, extra)); data += raw
    head = struct.pack("<4sIIIIIII", b"WPKZ", 2, sum(t[0] for t in table), 0, n, pool_id, 12, 0)
    head += b"../wpkz.pool".ljust(16, b"\0")
    return head + b"".join(struct.pack("<6I", *t) for t in table) + bytes(data)


def wpk3(tex_pixels, w, h):
    """smallest WPK3: one texture, no chunks"""
    raw = tex_pixels.astype("<u2").tobytes()
    name = b"t.dds".ljust(48, b"\0")
    off = 32 + 64
    hd = struct.pack("<4sIIIfIII", b"WPK3", 1, 0, 0, 0.0, 32, off, off)
    return hd + name + struct.pack("<HHIII", w, h, 0, off, len(raw)) + raw + b""


class Wpkz(unittest.TestCase):
    def run_pack(self, blob):
        f = os.path.join(tempfile.mkdtemp(), "x.wpk"); open(f, "wb").write(blob)
        return wpkz.unpack(f)

    def test_filters(self):
        rng = np.random.default_rng(1)
        a = rng.integers(0, 256, (7, 32), dtype=np.uint8)
        t1 = a.T.copy().tobytes()                                         # filter 1: byte planes
        d2 = np.diff(a.astype(np.int16), axis=0, prepend=np.zeros((1, 32), np.int16)).astype(np.uint8)
        t2 = d2.T.copy().tobytes()                                        # filter 2: planes of byte deltas
        idx = rng.integers(0, 3000, 500).astype("<u2"); dl = np.diff(idx.astype(np.int32), prepend=0).astype("<u2")
        t4 = (dl & 255).astype(np.uint8).tobytes() + (dl >> 8).astype(np.uint8).tobytes()
        blob = pack_blocks([(zlib.compress(t1), 224, 0x101, 32), (zlib.compress(t2), 224, 0x201, 32),
                            (zlib.compress(t4), 1000, 0x401, 0), (b"raw!", 4, 0, 0)])
        out = self.run_pack(blob)
        self.assertEqual(out[:224], a.tobytes()); self.assertEqual(out[224:448], a.tobytes())
        self.assertEqual(out[448:1448], idx.tobytes()); self.assertEqual(out[1448:], b"raw!")

    @unittest.skipIf(zc is None, "zstandard not installed")
    def test_texture_tiles_and_untile(self):
        w = h = 8
        px = np.arange(w * h, dtype=np.uint16) * 7                       # distinct pixels, raster order
        tiles = px.reshape(2, 4, 2, 4).transpose(0, 2, 1, 3).reshape(4, 16)   # what WPKZ stores: 4x4 tiles
        raw_tile = tiles.astype("<u2").tobytes()
        tags = bytes([9, 1, 9, 1])                                         # tag>=5: raw tile, tag 1: solid colour
        s_tags, s_col, s_raw = zc(tags), zc(struct.pack("<2H", 0x1234, 0x4321)), zc(tiles[0].astype("<u2").tobytes() + tiles[2].astype("<u2").tobytes())
        body = struct.pack("<4I", len(s_tags), len(s_col), 0, len(s_raw)) + s_tags + s_col + s_raw
        # streams: tags, colours, indices (none: no palette tiles), raw tiles
        hdr = wpk3(np.zeros(w * h, np.uint16), w, h)
        blob = pack_blocks([(zlib.compress(hdr[:96]), 96, 0x1, 0), (body, 128, 0x502, w)])
        out = self.run_pack(blob)
        got = np.frombuffer(out[96:], "<u2").reshape(h, w)
        t = tiles.copy(); t[1] = 0x1234; t[3] = 0x4321                    # solid tiles take the stored colour
        want = t.reshape(2, 2, 4, 4).transpose(0, 2, 1, 3).reshape(h, w)
        self.assertTrue((got == want).all())

    def test_plain_texture_block_is_not_untiled(self):
        # a texture stored as an ordinary block is already raster: the unpacker must leave it alone
        raw = bytes(range(128))
        out = self.run_pack(pack_blocks([(raw, 128, 0, 0)]))
        self.assertEqual(out, raw)

    @unittest.skipIf(zc is None, "zstandard not installed")
    def test_repack_roundtrip_and_loader_rules(self):
        rng = np.random.default_rng(7)
        data = bytearray(rng.integers(0, 256, 150000, dtype=np.uint8).tobytes())
        data[40000:120000] = bytes(80000)                                    # compressible span, plus repeats
        data[:4] = b"WPK3"
        z = wpkz.pack(bytes(data))
        f = os.path.join(tempfile.mkdtemp(), "r.wpk"); open(f, "wb").write(z)
        self.assertEqual(wpkz.check(f), [])
        self.assertEqual(wpkz.unpack(f), bytes(data))                         # no pool needed
        self.assertIsNone(wpkz.find_pool(f))
        hdr = struct.unpack_from("<4sIQIIII", z, 0)
        self.assertEqual((hdr[1], hdr[2], hdr[3], hdr[4], hdr[5]), (2, len(data), 3, 0, 0))

    def test_check_flags_what_the_game_rejects(self):
        def chk(blocks):
            f = os.path.join(tempfile.mkdtemp(), "c.wpk"); open(f, "wb").write(pack_blocks(blocks)); return wpkz.check(f)
        self.assertEqual(chk([(b"abcd", 4, 0, 0)]), [])
        self.assertTrue(chk([(b"ab", 4, 0, 0)]))                              # raw block with csize != usize
        self.assertTrue(chk([(b"x" * 8, 70000, 0x3, 0)]))                     # block bigger than 64 KB
        self.assertTrue(chk([(b"x" * 8, 8, 0x2, 0)]))                         # texture codec without filter 5
        self.assertTrue(chk([(b"x" * 8, 8, 0x501, 8)]))                       # filter 5 without the texture codec
        z = bytearray(wpkz.pack(b"WPK3" + bytes(100)))                        # self-contained pack...
        struct.pack_into("<I", z, 0x20 + 16, 0x10003)                         # ...whose block 0 claims to be in a pool
        f = os.path.join(tempfile.mkdtemp(), "p.wpk"); open(f, "wb").write(bytes(z))
        self.assertTrue(any("pool" in m for m in wpkz.check(f)))

    def test_tile_palettes(self):
        mix = wpkz._mix
        self.assertEqual(mix(0, 0xFFFF, 0, 2, 1, 3, 0), (((31*2+0+1)//3) << 11) | (((63*2+1)//3) << 5) | ((31*2+1)//3))
        self.assertEqual(mix(1, 0x1234, 0x1234, 1, 1, 2, 0), 0x1234)        # same colours stay (4444, 4 channels)
        self.assertEqual(mix(0, 0x8410, 0x8410, 2, 1, 3, 0xF800) >> 11, ((16 * 3 + 1) // 3 + 31) & 31)  # residual wraps per channel

    def test_filter3_word_delta(self):
        rng = np.random.default_rng(2)
        rows = rng.integers(0, 2**32, (5, 8), dtype=np.uint64).astype("<u4")        # 5 records of 32 bytes
        deltas = rows.copy(); deltas[1:] = (rows[1:].astype(np.uint64) - rows[:-1]).astype("<u4")
        enc = deltas.view(np.uint8).reshape(5, 32).T.copy().tobytes()
        self.assertEqual(wpkz.unfilter(enc, 3, 32), rows.tobytes())

    def test_bad_inputs(self):
        with self.assertRaises(wpkz.WpkzError):
            self.run_pack(b"NOPE" + bytes(60))
        with self.assertRaises(wpkz.WpkzError):                            # declared 3 bytes, block holds 2
            self.run_pack(pack_blocks([(b"ab", 3, 0, 0)]))

    @unittest.skipUnless(os.environ.get("VPK_WPKZ_SAMPLE") and os.environ.get("VPK_WPKZ_POOL"), "real sample not provided")
    def test_real_pack(self):
        p = E.Pack.load(os.environ["VPK_WPKZ_SAMPLE"], os.environ["VPK_WPKZ_POOL"])
        self.assertEqual((len(p.tex), len(p.chunks)), (73, 51))
        nb = 0
        for c in p.chunks:
            for b in c.batches:
                nb += 1
                if len(b.I): self.assertLess(int(b.I.max()), len(b.V))
        self.assertEqual(nb, 95); p.check()


if __name__ == "__main__":
    unittest.main()
