"""Glow % above 100: extra additive layers (lamp_edit.recolor / glow_layers / lamp_color)."""
import os, sys, tempfile, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np
import wpk_edit as E
import lamp_edit as L
from synth import make_pack


def pack_with_lamps(mirror=True):
    p = make_pack(os.path.join(tempfile.mkdtemp(), "maz_X.wpk"))
    L.add_lamp(p, (0x113,), "Rectangle", 1.0, 0.4, (3.0, 3.5, -20.0), "Rear", "Red", 0.5, mirror=mirror)
    return p


def stop(p):
    return sorted([l for l in L.find_lamps(p) if l.tag == 0x113], key=lambda l: float(l.center[0]))


def tris(p):
    return sum(len(b.I) // 3 for b in p.chunk(0x113).batches)


class Glow(unittest.TestCase):
    def test_100_percent_is_one_layer_at_full_colour(self):
        p = pack_with_lamps()
        n0, v0 = tris(p), sum(len(b.V) for b in p.chunk(0x113).batches)
        self.assertEqual(L.recolor(p, stop(p), None, 1.0), 1)
        b = p.chunk(0x113).batches[-1]
        self.assertEqual(int(b.V["rgba"][:, :3].max()), 255)
        self.assertEqual(tris(p), n0)
        self.assertEqual(sum(len(b.V) for b in p.chunk(0x113).batches), v0)
        self.assertAlmostEqual(L.lamp_color(p, stop(p))[1], 1.0, places=2)

    def test_above_100_stacks_layers(self):
        p = pack_with_lamps()
        n0 = tris(p)
        self.assertEqual(L.recolor(p, stop(p), None, 2.5), 3)
        self.assertEqual(tris(p), n0 * 3)
        b = p.chunk(0x113).batches[-1]
        self.assertEqual(int(b.V["rgba"][:, :3].max()), 212)               # 2.5 / 3 of 255, three of them add up to 2.5
        for l in stop(p):
            self.assertEqual(L.glow_layers(p, l), 3)
        self.assertAlmostEqual(L.lamp_color(p, stop(p))[1], 212 / 255 * 3, places=2)
        # the picture of the lamps list: still two lamps, not six
        self.assertEqual(len(stop(p)), 2)

    def test_applying_again_replaces_the_layers(self):
        p = pack_with_lamps()
        n0 = tris(p)
        L.recolor(p, stop(p), None, 2.0)
        L.recolor(p, stop(p), None, 2.0)
        self.assertEqual(tris(p), n0 * 2)                                   # not four
        L.recolor(p, stop(p), None, 1.0)
        self.assertEqual(tris(p), n0)
        self.assertEqual(sum(len(b.V) for b in p.chunk(0x113).batches), n0 * 2) 

    def test_two_lamps_in_one_batch_do_not_mix_up_rows(self):
        p = pack_with_lamps()
        n0 = tris(p)
        a, b = stop(p)
        L.recolor(p, [a], None, 2.0)
        L.recolor(p, [b], None, 3.0)                                        # b's copies sit after a's: rows interleave
        L.recolor(p, stop(p), None, 1.0)                                    # collapse both in one go
        self.assertEqual(tris(p), n0)
        for l in stop(p):
            self.assertEqual(L.glow_layers(p, l), 1)
        P = np.concatenate([bb.V["pos"] for bb in p.chunk(0x113).batches])
        self.assertAlmostEqual(abs(float(P[:, 0].mean())), 0.0, delta=0.01)      # the two lamps are still where they were (mirrored)

    def test_back_face_is_not_a_layer(self):
        p = pack_with_lamps(mirror=False)
        b = p.chunk(0x113).batches[-1]
        T = b.I.reshape(-1, 3)
        b.I = np.concatenate([T, T[:, ::-1]]).reshape(-1).astype("<u2")     # a double sided piece: the same triangles, reversed
        n0 = tris(p)
        self.assertEqual(L.glow_layers(p, stop(p)[0]), 1)
        L.recolor(p, stop(p), None, 1.0)
        self.assertEqual(tris(p), n0)

    def test_solid_lamps_stay_full_and_get_an_added_copy_above_100(self):
        p = pack_with_lamps()
        for b in p.chunk(0x113).batches:
            b.flags = 0                                                     # not added to the picture: a bulb
        n0 = tris(p)
        self.assertEqual(L.recolor(p, stop(p), None, 3.0), 3)               # the lamp itself + two additive copies
        self.assertEqual(tris(p), n0 * 3)
        solid = [b for b in p.chunk(0x113).batches if (b.flags & 3) != 2]
        self.assertEqual(sum(len(b.I) // 3 for b in solid), n0)
        self.assertEqual(int(solid[0].V["rgba"][:, :3].max()), 255)
        self.assertEqual(len(stop(p)), 2)                                   # still two lamps

    def test_tint_and_low_strength_still_work(self):
        p = pack_with_lamps()
        L.recolor(p, stop(p), "Amber", 0.4)
        c = p.chunk(0x113).batches[-1].V["rgba"][0, :3].astype(int).tolist()
        self.assertEqual(c, [round(255 * 0.4), round(150 * 0.4), round(20 * 0.4)])

    def test_survives_a_save_and_load(self):
        p = pack_with_lamps()
        L.recolor(p, stop(p), None, 2.0)
        path = os.path.join(tempfile.mkdtemp(), "maz_X.wpk")
        p.save(path, backup=False)
        q = E.Pack.load(path)
        for l in stop(q):
            self.assertEqual(L.glow_layers(q, l), 2)


class BulbBoost(unittest.TestCase):
    """bulbs / reflectors are drawn solid (not additive): Glow % above 100 adds an additive copy on top"""

    def pack(self, prog=2):
        p = make_pack(os.path.join(tempfile.mkdtemp(), "maz_X.wpk"))
        for c in p.chunks:
            for b in c.batches:
                if c.tag in (0x110, 0x111):
                    b.prog = prog                                               # a lamp (car_blend), not the car's paint
        return p

    def bulbs(self, p, tag=0x111):
        return [l for l in L.find_lamps(p) if l.tag == tag]

    def add_tris(self, p, tag=0x111):
        return sum(len(b.I) // 3 for b in p.chunk(tag).batches if (b.flags & 3) == 2)

    def plain_tris(self, p, tag=0x111):
        return sum(len(b.I) // 3 for b in p.chunk(tag).batches if (b.flags & 3) != 2)

    def test_200_adds_one_additive_copy_and_keeps_the_bulb_full(self):
        p = self.pack()
        n0 = self.plain_tris(p)
        nl = len(L.find_lamps(p))
        self.assertEqual(L.recolor(p, self.bulbs(p), None, 2.0), 2)
        self.assertEqual(self.plain_tris(p), n0)                              # the bulb itself is untouched
        self.assertEqual(self.add_tris(p), n0)                                # one additive copy
        solid = [b for b in p.chunk(0x111).batches if (b.flags & 3) != 2][0]
        add = [b for b in p.chunk(0x111).batches if (b.flags & 3) == 2][0]
        self.assertEqual(add.tex, solid.tex)
        self.assertEqual(int(solid.V["rgba"][:, :3].max()), 255)
        self.assertEqual(int(add.V["rgba"][:, :3].max()), 255)
        self.assertEqual(len(L.find_lamps(p)), nl)                            # the copy is not a lamp of its own
        self.assertAlmostEqual(L.lamp_color(p, self.bulbs(p))[1], 2.0, places=2)
        self.assertEqual(L.glow_layers(p, self.bulbs(p)[0]), 2)

    def test_250_and_300(self):
        p = self.pack()
        n0 = self.plain_tris(p)
        self.assertEqual(L.recolor(p, self.bulbs(p), None, 2.5), 3)
        self.assertEqual(self.add_tris(p), 2 * n0)
        add = [b for b in p.chunk(0x111).batches if (b.flags & 3) == 2][0]
        self.assertEqual(int(add.V["rgba"][:, :3].max()), round(255 * 0.75))
        self.assertAlmostEqual(L.lamp_color(p, self.bulbs(p))[1], 2.5, places=1)
        L.recolor(p, self.bulbs(p), None, 3.0)
        self.assertEqual(self.add_tris(p), 2 * n0)

    def test_reapply_replaces_and_100_removes_it(self):
        p = self.pack()
        n0 = self.plain_tris(p)
        nb = len(p.chunk(0x111).batches)
        L.recolor(p, self.bulbs(p), None, 3.0)
        L.recolor(p, self.bulbs(p), None, 2.0)
        self.assertEqual(self.add_tris(p), n0)                                # not three
        L.recolor(p, self.bulbs(p), None, 1.0)
        self.assertEqual(self.add_tris(p), 0)
        self.assertEqual(len(p.chunk(0x111).batches), nb)                     # the emptied boost batch is gone
        L.recolor(p, self.bulbs(p), None, 2.0)
        L.recolor(p, self.bulbs(p), None, 0.6)                                # dimming also removes it
        self.assertEqual(self.add_tris(p), 0)
        solid = [b for b in p.chunk(0x111).batches if (b.flags & 3) != 2][0]
        self.assertEqual(int(solid.V["rgba"][:, :3].max()), round(255 * 0.6))

    def test_tint_goes_to_the_copy(self):
        p = self.pack()
        L.recolor(p, self.bulbs(p), "Amber", 2.0)
        add = [b for b in p.chunk(0x111).batches if (b.flags & 3) == 2][0]
        self.assertEqual(add.V["rgba"][0, :3].astype(int).tolist(), [255, 150, 20])

    def test_copy_follows_the_bulb(self):
        p = self.pack()
        L.recolor(p, self.bulbs(p), None, 2.0)
        ls = self.bulbs(p)
        L.transform(p, ls + L.boost_pieces(p, ls), move=(0.3, 0.2, -0.1), scale=(1.2, 1, 1), rot=(0, 20, 0))
        self.assertEqual(len(self.bulbs(p)), len(ls))                         # still hidden, i.e. still exactly on the bulb
        self.assertEqual(self.add_tris(p), self.plain_tris(p))
        n = len(L.find_lamps(p))
        L.recolor(p, self.bulbs(p), None, 1.0)                                # found it again after the move
        self.assertEqual(self.add_tris(p), 0)
        self.assertEqual(len(L.find_lamps(p)), n)

    def test_mirror_copy_and_delete(self):
        p = self.pack()
        L.recolor(p, self.bulbs(p), None, 2.0)
        ls = self.bulbs(p)
        L.copy_lamps(p, ls + L.boost_pieces(p, ls), mirror_x=True)
        self.assertEqual(len(self.bulbs(p)), 2)
        self.assertEqual(self.add_tris(p), self.plain_tris(p))
        left = [l for l in self.bulbs(p) if l.center[0] < 0]
        L.recolor(p, left, None, 1.0)                                         # only the mirrored one loses its copy
        self.assertEqual(self.add_tris(p), self.plain_tris(p) // 2)
        L.delete_lamps(p, self.bulbs(p) + L.boost_pieces(p, self.bulbs(p)))
        self.assertEqual(self.add_tris(p), 0)
        self.assertEqual(self.plain_tris(p), 0)

    def test_boost_alpha_follows_the_games_blend(self):
        """the game adds the copy with SRC_ALPHA x vertex alpha: a solid lamp's alpha (ignored when solid) must not dim it.
        An alpha-blended lamp keeps its own."""
        for prog, flags, want in ((2, 0, 255), (0, 0, 255), (2, 1, 200)):
            p = self.pack(prog)
            for b in p.chunk(0x111).batches:
                b.flags = flags
                b.V["rgba"] = (255, 255, 255, 200)
            L.recolor(p, self.bulbs(p), None, 2.0)
            add = [b for b in p.chunk(0x111).batches if (b.flags & 3) == 2][0]
            self.assertEqual(int(add.V["rgba"][:, 3].min()), want, (prog, flags))
            self.assertEqual(add.prog, prog)

    def test_car_paint_pieces_are_not_boosted(self):
        """real cars keep the pop-up headlamp bodies in a paint batch (prog 1): an added copy would only make a glowing panel"""
        p = self.pack(1)
        n = len(L.find_lamps(p))
        self.assertEqual(L.recolor(p, self.bulbs(p), None, 3.0), 1)
        self.assertEqual(self.add_tris(p), 0)
        self.assertEqual(len(L.find_lamps(p)), n)
        self.assertEqual(L.boost_pieces(p, self.bulbs(p)), [])

    def test_a_stock_additive_glow_on_the_same_triangles_is_not_a_boost(self):
        """real cars (maz_NCEC ...) have an additive glow batch drawn on the same triangles as a lamp's solid / alpha batch: it is a lamp of its
        own, the boost must neither take it over, hide it nor cut rows out from under a recolor of it"""
        p = self.pack()
        c = p.chunk(0x111)
        solid = c.batches[0]
        glow = solid.copy()
        glow.flags = (solid.flags & ~3) | 2                                  # the same triangles, additive, pad 0 (stock)
        c.batches.append(glow)
        g0 = len(glow.I)
        both = [l for l in L.find_lamps(p) if l.tag == 0x111]
        L.recolor(p, both, None, 3.0)                                       # must not raise, whatever the order of the lamps
        stock = c.batches[1]
        self.assertEqual(stock.pad, 0)
        self.assertEqual(stock.flags & 3, 2)
        self.assertEqual(L.glow_layers(p, next(l for l in L.find_lamps(p) if l.tag == 0x111 and l.bi == 1)), 3)   # it stacked its own layers
        marked = [b for b in c.batches if b.pad == L.BOOST_PAD]
        self.assertEqual(len(marked), 1)                                      # the solid lamp's boost went to a batch of its own
        self.assertEqual(len(marked[0].I), 2 * len(solid.I))
        L.recolor(p, [l for l in L.find_lamps(p) if l.tag == 0x111], None, 1.0)
        self.assertFalse([b for b in c.batches if b.pad == L.BOOST_PAD])
        self.assertEqual(len(c.batches[1].I), g0)

    def test_garage_part_stays_at_100(self):
        p = self.pack()
        L.copy_lamps(p, self.bulbs(p), into=0x110)
        g = self.bulbs(p, 0x110)
        self.assertEqual(L.recolor(p, g, None, 3.0), 1)
        self.assertEqual(self.add_tris(p, 0x110), 0)
        self.assertEqual(int(p.chunk(0x110).batches[0].V["rgba"][:, :3].max()), 255)

    def test_survives_a_save_and_load(self):
        p = self.pack()
        L.recolor(p, self.bulbs(p), None, 2.0)
        path = os.path.join(tempfile.mkdtemp(), "maz_X.wpk")
        p.save(path, backup=False)
        q = E.Pack.load(path)
        self.assertEqual(len(self.bulbs(q)), len(self.bulbs(p)))
        self.assertEqual(self.add_tris(q), self.plain_tris(q))
        self.assertAlmostEqual(L.lamp_color(q, self.bulbs(q))[1], 2.0, places=2)
        L.recolor(q, self.bulbs(q), None, 1.0)
        self.assertEqual(self.add_tris(q), 0)
        q.check()

    def test_flat_colour_keeps_the_copy_on_the_bulb(self):
        p = self.pack()
        L.recolor(p, self.bulbs(p), None, 2.0)
        ls = self.bulbs(p)
        tg = L.flatten(p, ls + L.boost_pieces(p, ls))
        L.recolor(p, tg, "Warm white", 2.0)
        self.assertEqual(len(self.bulbs(p)), 1)
        self.assertEqual(self.add_tris(p), self.plain_tris(p))


if __name__ == "__main__":
    unittest.main(verbosity=2)
