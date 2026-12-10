"""Independent check of a boosted car .wpk against the game's loader and draw rules (render.c / render_hq.inc of Re3DXPlus v10.191).
Parses the file the way wpk_open does, not through the tool's own reader."""
import os, struct, sys, tempfile
import numpy as np
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
import wpk_edit as E
import lamp_edit as L
from synth import make_pack

POOL_VERTS = 65536
LAMP_OFF, LAMP_ON, RUN, STOP, LIGHT = 0x110, 0x111, 0x112, 0x113, 0x114


def game_open(path):
    d = open(path, "rb").read()
    magic, n_tex, n_chunk, n_batch, csize, tex_off, chunk_off, batch_off = struct.unpack_from("<4sIIIfIII", d, 0)
    assert magic == b"WPK3", magic
    stride, rec = 32, 28
    chunks = []
    for i in range(n_chunk):
        v = struct.unpack_from("<6fIII", d, chunk_off + 36 * i)
        first, n, group = v[6], v[7], v[8]
        assert first <= n_batch and n <= n_batch - first, "wpk_chunk_valid"
        chunks.append(dict(first=first, n=n, group=group))
    batches, pools, verts, errs = [], 0, 0, []
    for i in range(n_batch):
        tex, flags, voff, vcnt, ioff, icnt = struct.unpack_from("<HHIIII", d, batch_off + rec * i)
        prog, pad, env, spec, power = struct.unpack_from("<BBHHH", d, batch_off + rec * i + 20)
        assert voff + vcnt * stride <= len(d) and ioff + icnt * 2 <= len(d), "invalid file ranges"
        assert vcnt <= POOL_VERTS, "exceeds vertex limit"
        if not pools or vcnt > POOL_VERTS - verts:
            pools += 1; verts = 0
        idx = np.frombuffer(d, "<u2", icnt, ioff)
        if len(idx):
            assert int(idx.max()) < vcnt, "index >= vertices (wpk_indices_valid)"
        V = np.frombuffer(d, np.uint8, vcnt * stride, voff).reshape(vcnt, stride)
        alpha = V[:, 23] if vcnt else np.zeros(0, np.uint8)
        cutout = bool((alpha < 128).any())               # the loader: v[stride*k+23] < 128 (before tex alpha)
        batches.append(dict(tex=tex, flags=flags, prog=prog if prog < 3 else 0, vcnt=vcnt, icnt=icnt, cutout=cutout, rgba=V[:, 20:24].copy()))
        verts += vcnt
    return chunks, batches, pools


def drawn(chunks, batches, lamps_on, braking, headlamps_off=False):
    """what render_hq.inc draws of the lamp chunks: [(group, batch, pass, blendfunc)]"""
    out = []
    for ch in chunks:
        g = ch["group"]
        if g in (LAMP_OFF, LAMP_ON):
            if (g == LAMP_ON) != (lamps_on and not headlamps_off):
                continue
        elif g in (RUN, STOP, LIGHT):
            if not lamps_on or (g == STOP and not braking) or (g == RUN and braking):
                continue
        else:
            continue
        for i in range(ch["first"], ch["first"] + ch["n"]):
            b = batches[i]
            if not b["icnt"]:
                continue
            blend = b["flags"] & 3
            kind = "BLEND" if blend else ("CUTOUT" if b["cutout"] else "OPAQUE")
            out.append((hex(g), i, kind, "SRC_ALPHA,ONE" if blend == 2 else ("SRC_ALPHA,1-SRC_ALPHA" if blend else "none")))
    return out


def shade(prog, tex_rgba, vcol, light=0.6, env=0.5):
    """one lamp pixel by render.c's FS_LIT / VS_LIT (the diffuse+ambient term `light`, a flat environment `env`), then the blend"""
    t = np.array(tex_rgba, float) / 255
    vc = np.array(vcol, float) / 255
    d = np.clip(light * vc[:3], 0, 1)
    if prog == 0:
        c = t * np.append(d, vc[3])
    elif prog == 1:
        e = env * d
        c = np.append(t[:3] * d + vc[3] * e, 1.0)
    else:
        c = np.append(t[:3] * 0.9 + 0.1 * env, t[3]) * np.append(d, vc[3])
    return c


def blend(dst, src, additive):
    a = src[3]
    return np.clip(dst * (1 - a) + src[:3] * a, 0, 1) if not additive else np.clip(dst + src[:3] * a, 0, 1)


def report(prog, vertex_alpha=255, strength=2.0):
    p = make_pack(os.path.join(tempfile.mkdtemp(), "maz_X.wpk"))
    for c in p.chunks:
        if c.tag == LAMP_ON:
            for b in c.batches:
                b.prog = prog
                b.V["rgba"] = (255, 255, 255, vertex_alpha)
    ls = [l for l in L.find_lamps(p) if l.tag == LAMP_ON]
    L.copy_lamps(p, ls, into=LAMP_OFF)
    L.recolor(p, [l for l in L.find_lamps(p) if l.tag == LAMP_ON], None, strength)
    path = os.path.join(tempfile.mkdtemp(), "maz_X.wpk")
    p.save(path, backup=False)
    chunks, batches, pools = game_open(path)
    return chunks, batches, pools


if __name__ == "__main__":
    for prog in (0, 1, 2):
        chunks, batches, pools = report(prog)
        print("== bulb prog %d: file parses the way wpk_open reads it (%d chunks, %d batches, %d pool(s))" % (prog, len(chunks), len(batches), pools))
        for name, lo, br in (("garage", 0, 0), ("race, lamps on", 1, 0), ("race, braking", 1, 1)):
            d = [x for x in drawn(chunks, batches, lo, br) if x[0] in ("0x110", "0x111")]
            print("   %-15s %s" % (name, d))
        # the pixel: a bulb texel (200,190,120) in the lit shader, over a dark background
        dst = np.array([0.05, 0.05, 0.05])
        for va in (255, 128, 0):
            ch, ba, _ = report(prog, vertex_alpha=va)
            solid = next(b for c in ch if c["group"] == LAMP_ON for b in [ba[i] for i in range(c["first"], c["first"] + c["n"])] if (b["flags"] & 3) != 2)
            add = [b for c in ch if c["group"] == LAMP_ON for b in [ba[i] for i in range(c["first"], c["first"] + c["n"])] if (b["flags"] & 3) == 2]
            v0 = solid["rgba"][0]
            px = shade(prog, (200, 190, 120, 255), v0)[:3]            # the solid pass: no blending, alpha unused
            if add:
                px2 = blend(px, shade(prog, (200, 190, 120, 255), add[0]["rgba"][0]), True)
            else:
                px2 = px
            print("   vertex alpha %3d: solid pixel %s -> with boost %s   (boost copy vertex alpha %s, cutout flag solid=%s boost=%s)" % (
                va, np.round(px, 3), np.round(px2, 3), int(add[0]["rgba"][0][3]) if add else None, solid["cutout"], add[0]["cutout"] if add else None))
