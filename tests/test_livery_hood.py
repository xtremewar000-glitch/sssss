"""A bonnet with its own flat, non-'body' texture (e.g. per_MYVI_Hood, 512 x 512) must get p1..p5 paint copies from
livery.apply_palette, otherwise the hood stays white while the body changes colour in the game."""
import os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import wpk_edit as E, livery
from synth import make_pack

COLS = ["#1f4aa8", "#c4200f", "#f2f2f0", "#9aa0a2", "#17181a"]


def white(w, h):
    return np.full((h, w), 0xFFFF, "<u2").tobytes()


def hood_pack(hood_tag):
    p = make_pack(os.path.join(tempfile.mkdtemp(), "maz_X.wpk"))
    p.tex = [dict(name="per_X_body", w=64, h=64, fmt=0, raw=white(64, 64)),
             dict(name="per_X_Hood", w=512, h=512, fmt=0, raw=white(512, 512))]
    for c in p.chunks:
        for b in c.batches:
            b.tex = 0
        if c.tag == 0x126:
            c.tag = hood_tag
            for b in c.batches:
                b.tex, b.prog = 1, 0                       # flat, own texture, name has neither 'body' nor 'paint'
    p.chunks.sort(key=lambda c: c.tag)
    # the box UVs from synth are random in 0..1: enough texels are covered to count as paint
    return p


class HoodPaints(unittest.TestCase):
    def check(self, tag):
        p = hood_pack(tag)
        r = livery.apply_palette(p, COLS)
        self.assertIn("per_X_Hood", r["textures"])
        for k in range(1, 6):
            j = p.tex_index("p%d:per_X_Hood" % k)
            self.assertIsNotNone(j, "p%d:per_X_Hood missing" % k)
        px = [tuple(p.decode_tex(p.tex_index("p%d:per_X_Hood" % k))[..., :3].reshape(-1, 3).mean(0).round()) for k in range(1, 6)]
        self.assertEqual(len(set(px)), 5, "the five hood paints must differ")
        self.assertIsNotNone(p.tex_index("p1:per_X_body"))

    def test_bonnet_a_slot(self):
        self.check(0x126)

    def test_bonnet_b_slot_big_texture(self):
        self.check(0x127)                                 # used to be skipped: 512 x 512 is over the 256 x 256 cap


if __name__ == "__main__":
    unittest.main(verbosity=2)
