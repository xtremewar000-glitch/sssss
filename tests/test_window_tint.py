"""Window tint (wpk_texmgr.set_window_opacity): the glass gets clearer only where the windows read the picture, colour kept."""
import os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
import wpk_edit as E, wpk_texmgr as TM
from synth import make_pack
from wpk_view import VERTEX_LIT


def quad(u0, v0, u1, v1):
    """a small triangle pair whose UVs sit in the box u0..u1, v0..v1"""
    V = np.zeros(4, VERTEX_LIT)
    V["pos"] = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    V["rgba"] = 255
    V["uv"] = [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]
    return V, np.array([0, 1, 2, 0, 2, 3], "<u2")


def texture():
    """256 x 256 like a real glass sheet: opaque black, a dark green window patch bottom right, a pale lamp patch, a badge"""
    a = np.zeros((256, 256, 4), np.uint8)
    a[..., 3] = 240
    a[224:256, 224:256] = (16, 32, 16, 176)       # window tint
    a[200:224, 192:256] = (240, 240, 240, 112)    # pale lamp cover
    rs = np.random.RandomState(3)
    a[10:60, 130:240] = rs.randint(0, 16, (50, 110, 4)).astype(np.uint8) * 16     # a detailed badge the same draw also uses
    a[10:60, 130:240, 3] = 240
    return a


def pack_with(a, flags=1):
    p = make_pack(os.path.join(tempfile.mkdtemp(), "maz_X.wpk"))
    p.tex = [dict(name="body_red", w=4, h=4, fmt=0, raw=np.full((4, 4), 0xF800, "<u2").tobytes())]
    p.add_texture("X_glass.dds", Image.fromarray(a, "RGBA"))
    for c in p.chunks:
        for b in c.batches:
            b.tex = 0
    win, lamp = quad(0.90, 0.90, 0.99, 0.99), quad(0.78, 0.80, 0.98, 0.86)
    tag0 = p.chunks[0]
    badge = quad(0.52, 0.05, 0.92, 0.23)
    tag0.batches += [E.Batch(1, flags, 2, 0, 0xFFFF, 0xFFFF, 0, *win), E.Batch(1, flags, 2, 0, 0xFFFF, 0xFFFF, 0, *lamp),
                     E.Batch(1, flags, 2, 0, 0xFFFF, 0xFFFF, 0, *badge)]
    return p


class WindowTint(unittest.TestCase):
    def test_report(self):
        p = pack_with(texture())
        r = TM.window_tint_report(p)
        self.assertEqual(len(r), 1)
        slot, name, opacity, texels, draws, ok, why = r[0]
        self.assertEqual((name, ok, draws), ("X_glass.dds", True, 3))
        self.assertEqual(opacity, 69)                      # 176 / 255
        self.assertGreater(texels, 100)

    def test_lowers_only_what_the_glass_reads(self):
        p = pack_with(texture())
        before = p.decode_tex(1).copy()
        res = TM.set_window_opacity(p, 56)                 # 143 -> stored as 144 (4 bit alpha)
        self.assertEqual(res["textures"], ["X_glass.dds"])
        after = p.decode_tex(1)
        core = after[233:250, 233:250]                                            # inside what the window quad reads
        self.assertTrue((core[..., 3] == 144).all())                              # 56 % -> 143 -> 144 (4 bit alpha)
        self.assertEqual(core[0, 0, :3].tolist(), [16, 32, 16])                   # colour kept
        self.assertTrue((after[226:229, 226:229, 3] == 176).all())                # green texels the glass does not read stay
        self.assertTrue((after[200:224, 192:256, 3] == 112).all())              # the clear lamp cover is untouched
        self.assertTrue((after[10:60, 130:240] == before[10:60, 130:240]).all())  # the detailed badge is untouched even though a glass draw reads it
        self.assertTrue((after[100:180] == before[100:180]).all())                # so is everything the glass does not read

    def test_already_clear_changes_nothing(self):
        p = pack_with(texture())
        self.assertEqual(TM.set_window_opacity(p, 90)["textures"], [])

    def test_opaque_picture_gets_alpha(self):
        a = texture()
        a[..., 3] = 255
        p = pack_with(a)
        self.assertEqual(p.tex[1]["fmt"], 0)                # RGB565: no transparency at all
        TM.set_window_opacity(p, 50)
        self.assertEqual(p.tex[1]["fmt"], 1)                # RGBA4444 now
        self.assertLess(int(p.decode_tex(1)[226:254, 226:254, 3].max()), 255)

    def test_opaque_draws_are_left_alone(self):
        p = pack_with(texture(), flags=0)                  # not see-through: not glass
        self.assertEqual(TM.window_tint_report(p), [])
        self.assertEqual(TM.set_window_opacity(p, 10)["textures"], [])

    def test_lamp_sprites_are_not_glass(self):
        p = pack_with(texture())
        glass = p.chunks[0].batches[-3:]
        del p.chunks[0].batches[-3:]
        other = next(c for c in p.chunks if c.tag != 0)
        other.batches += glass                              # plain lamp sprites (not the body, not the glass shader)
        for b in glass:
            b.prog = 0
        self.assertEqual(TM.window_tint_report(p), [])

    def test_body_prog0_glass_of_wpkz_packs(self):
        p = pack_with(texture())
        for b in p.chunks[0].batches[-3:]:
            b.prog = 0                                      # WPKZ packs: the windows are the body's own alpha-blended draw
        r = TM.window_tint_report(p)
        self.assertEqual(len(r), 1)
        self.assertEqual(TM.set_window_opacity(p, 10)["textures"], ["X_glass.dds"])
        a = np.zeros((256, 256, 4), np.uint8)
        p2 = pack_with(texture(), flags=1)
        for b in p2.chunks[0].batches[-3:]:
            b.prog = 0
        t = p2.decode_tex(1).copy(); t[..., 3] = 255        # fully opaque picture: not see-through, not glass
        from PIL import Image as _I
        p2.add_texture("X_glass.dds", _I.fromarray(t, "RGBA"))
        self.assertEqual(TM.window_tint_report(p2), [])

    def test_borrowed_texture_not_editable(self):
        p = pack_with(texture())
        p.tex[1]["raw"] = b""
        r = TM.window_tint_report(p)
        self.assertFalse(r[0][5])
        self.assertEqual(TM.set_window_opacity(p, 10)["textures"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
