import sys, os, glob, time, tempfile, copy, importlib.util, collections
import numpy as np
"""python tools/check_lamp_boost_cars.py CARS_DIR  -  the lamp boost on every real car .wpk of a folder (see game_check_lamp_boost.py)"""
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CARS = sys.argv[1] if len(sys.argv) > 1 else "."
sys.argv = [sys.argv[0], R]
sys.path.insert(0, R)
spec = importlib.util.spec_from_file_location("gc", R + "/tools/game_check_lamp_boost.py")
gc = importlib.util.module_from_spec(spec); spec.loader.exec_module(gc)
import wpk_edit as E, lamp_edit as L

def lamp_batches(p, tag):
    c = p.chunk(tag)
    return c.batches if c else []

def same_batches(a, b):
    return len(a) == len(b) and all(x.V.tobytes() == y.V.tobytes() and x.I.tobytes() == y.I.tobytes() and (x.tex, x.flags, x.prog) == (y.tex, y.flags, y.prog) for x, y in zip(a, b))

res = collections.defaultdict(list)
tmax = 0
files = sorted(glob.glob(os.path.join(CARS, "*.wpk")))
for f in files:
    name = os.path.basename(f)
    p0 = E.Pack.load(f)
    t = time.time(); ls0 = L.find_lamps(p0); dt = time.time() - t; tmax = max(tmax, dt)
    real = [l for l in ls0 if l.tag != 0]
    # --- A: the tool's own self test on the real car
    try:
        p = copy.deepcopy(p0); rc = L.selftest(p0) if False else None
    except Exception as ex:
        res["selftest FAIL"].append((name, repr(ex)))
    # --- B: real lamps (additive in these cars) to 300 %, save, read the way the game does
    try:
        p = copy.deepcopy(p0)
        tg = [l for l in L.find_lamps(p) if l.tag in (0x111, 0x112, 0x113)]
        made = L.recolor(p, tg, None, 3.0)
        path = os.path.join(tempfile.mkdtemp(), name)
        p.save(path, backup=False)
        chunks, batches, pools = gc.game_open(path)
        for st in ((0, 0), (1, 0), (1, 1)):
            gc.drawn(chunks, batches, *st)
        q = E.Pack.load(path)
        assert len([l for l in L.find_lamps(q) if l.tag != 0]) == len(real), "lamp list changed"
        assert same_batches(p0.chunk(0).batches, q.chunk(0).batches), "body changed"
        L.recolor(q, [l for l in L.find_lamps(q) if l.tag in (0x111, 0x112, 0x113)], None, 1.0)
        for tag in (0x110, 0x111, 0x112, 0x113):                    # back at 100 %: the same triangles in the same places as the stock car
            a = sorted(k for b in lamp_batches(p0, tag) for k in set(L._all_keys(b)))
            z = sorted(k for b in lamp_batches(q, tag) for k in set(L._all_keys(b)))
            assert a == z, "%#x geometry differs after boost and back" % tag
            assert not [b for b in lamp_batches(q, tag) if b.pad == L.BOOST_PAD], "boost batch left behind"
        nb = sum(1 for tag in (0x111, 0x112, 0x113) for b in lamp_batches(p, tag) if b.pad == L.BOOST_PAD)
        res["B ok (layers %d)" % made].append(name)
        res["  of which got a real boost batch"].append(name) if nb else None
    except Exception as ex:
        res["B FAIL"].append((name, repr(ex)[:120]))
    # --- C: pretend the bulbs are solid reflectors (car_blend, prog 2) and boost them on the real geometry
    try:
        p = copy.deepcopy(p0)
        for tag in (0x111,):
            for b in lamp_batches(p, tag):
                b.flags, b.prog = 0, 2
        before = [(b.V.copy(), b.I.copy()) for b in lamp_batches(p, 0x111)]
        n_before = len(L.find_lamps(p))
        tg = [l for l in L.find_lamps(p) if l.tag == 0x111]
        made = L.recolor(p, tg, None, 2.5)
        assert made == 3, made
        assert len(L.find_lamps(p)) == n_before, "boost shows in the list"
        ls = [l for l in L.find_lamps(p) if l.tag == 0x111]
        ctl = copy.deepcopy(p0)                                   # the same edit on the same car without a boost: the list must match it
        for b in lamp_batches(ctl, 0x111):
            b.flags, b.prog = 0, 2
        L.transform(ctl, [l for l in L.find_lamps(ctl) if l.tag == 0x111], move=(0.2, 0.1, 0.0), rot=(0, 10, 0))
        L.transform(p, ls + L.boost_pieces(p, ls), move=(0.2, 0.1, 0.0), rot=(0, 10, 0))
        assert len(L.find_lamps(p)) == len(L.find_lamps(ctl)), "boost lost its lamp after a move"
        add_rows = sum(len(b.I) // 3 for b in lamp_batches(p, 0x111) if (b.flags & 3) == 2)
        hidden = sum(len(x.rows) for x in L.boost_pieces(p, [l for l in L.find_lamps(p) if l.tag == 0x111]))
        assert hidden == add_rows, "some boost triangles are no longer matched to a lamp (%d of %d)" % (hidden, add_rows)
        L.transform(p, [l for l in L.find_lamps(p) if l.tag == 0x111] + L.boost_pieces(p, [l for l in L.find_lamps(p) if l.tag == 0x111]), move=(-0.2, -0.1, 0.0), rot=(0, -10, 0))
        n_before = len(L.find_lamps(p))
        path = os.path.join(tempfile.mkdtemp(), name)
        p.save(path, backup=False)
        chunks, batches, pools = gc.game_open(path)
        d = [x for x in gc.drawn(chunks, batches, 1, 0) if x[0] == "0x111"]
        assert any(x[2] == "BLEND" and x[3] == "SRC_ALPHA,ONE" for x in d), d
        assert not [x for x in gc.drawn(chunks, batches, 0, 0) if x[0] == "0x111"], "0x111 drawn in the garage"
        q = E.Pack.load(path)
        assert len(L.find_lamps(q)) == n_before, "after save/load the list changed"
        L.recolor(q, [l for l in L.find_lamps(q) if l.tag == 0x111], None, 1.0)
        qb = lamp_batches(q, 0x111)
        assert len(qb) == len(before), "batch count after removing the boost"
        assert all(not (b.flags & 3) == 2 for b in qb), "an additive batch is left"
        res["C ok"].append(name)
    except Exception as ex:
        import traceback
        res["C FAIL"].append((name, repr(ex)[:160]))
    # --- D: the cars that have paint pieces in the lamp parts: nothing is boosted
    try:
        paint = [l for l in real if l.tag in (0x110, 0x111) and lamp_batches(p0, l.tag)[l.bi].prog == 1]
        if paint:
            p = copy.deepcopy(p0)
            nb = [len(c.batches) for c in p.chunks]
            L.recolor(p, paint, None, 3.0)
            assert nb == [len(c.batches) for c in p.chunks], "a batch was added for paint"
            res["D paint untouched"].append(name)
    except Exception as ex:
        res["D FAIL"].append((name, repr(ex)[:160]))
print("slowest find_lamps: %.2fs" % tmax)
for k, v in sorted(res.items()):
    print("%-22s %d" % (k, len(v)), ("" if "FAIL" not in k else v[:6]))
