"""Tesselador STEP (AP203/AP214) mínimo: planos, cilindros, cones, esferas, toros; B-splines por aproximação.
Saída: por sólido -> {tri: [(p0,p1,p2,n0,n1,n2)...], edges: [[p...],...], color}
Uso: python3 -I step_tess.py ficheiro.stp escala saida.json
"""
import re, sys, json, math
import numpy as np
from matplotlib.path import Path
from scipy.spatial import Delaunay

# ----------------------------------------------------------------- parser
def tokenize_args(s, i):
    """parse lista começando em s[i]=='(' ; devolve (lista, j)"""
    assert s[i] == '('
    out = []; i += 1
    while True:
        while s[i] in ' \t\r\n,': i += 1
        c = s[i]
        if c == ')': return out, i + 1
        if c == '(':
            v, i = tokenize_args(s, i); out.append(v)
        elif c == "'":
            j = i + 1
            while True:
                if s[j] == "'" and (j + 1 < len(s) and s[j + 1] == "'"): j += 2; continue
                if s[j] == "'": break
                j += 1
            out.append(('str', s[i + 1:j])); i = j + 1
        elif c == '#':
            m = re.match(r'#(\d+)', s[i:]); out.append(('ref', int(m.group(1)))); i += len(m.group(0))
        elif c == '.':
            m = re.match(r'\.([A-Z_0-9]*)\.', s[i:]); out.append(('enum', m.group(1))); i += len(m.group(0))
        elif c in '*$':
            out.append(None); i += 1
        elif c.isalpha():   # tipo tipado, ex. LENGTH_MEASURE(1.0)
            m = re.match(r'([A-Z_0-9]+)\s*', s[i:]); i += len(m.group(0))
            v, i = tokenize_args(s, i); out.append(('typed', m.group(1), v))
        else:
            m = re.match(r'[-+0-9.Ee]+', s[i:]); out.append(float(m.group(0))); i += len(m.group(0))

def load(fn):
    t = open(fn, encoding='latin-1').read()
    t = t[t.index('DATA;') + 5:]
    E = {}
    for m in re.finditer(r'#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|ENDSEC)', t, re.S):
        body = m.group(2).replace('\r', '').replace('\n', '')
        body = body.strip()
        if body.startswith('('):          # entidade complexa
            parts = {}; i = 1
            while True:
                while body[i] in ' \t': i += 1
                if body[i] == ')': break
                mm = re.match(r'([A-Z_0-9]+)\s*', body[i:]); i += len(mm.group(0))
                v, i = tokenize_args(body, i); parts[mm.group(1)] = v
            E[int(m.group(1))] = ('COMPLEX', parts)
        else:
            mm = re.match(r'([A-Z_0-9]+)\s*', body)
            v, _ = tokenize_args(body, len(mm.group(0)))
            E[int(m.group(1))] = (mm.group(1), v)
    return E

R = lambda a: a[1]   # ref -> id

class Step:
    def __init__(s, fn, scale=1.0):
        s.E = load(fn); s.k = scale
    def typ(s, i): return s.E[i][0]
    def args(s, i): return s.E[i][1]
    def pt(s, i): return np.array(s.args(i)[1], float) * s.k
    def dirn(s, i): v = np.array(s.args(i)[1], float); return v / np.linalg.norm(v)
    def axis(s, i):
        a = s.args(i); o = s.pt(R(a[1]))
        z = s.dirn(R(a[2])) if len(a) > 2 and a[2] else np.array([0, 0, 1.0])
        if len(a) > 3 and a[3]:
            x = s.dirn(R(a[3])); x = x - z * (x @ z); x /= np.linalg.norm(x)
        else:
            x = np.cross(z, [1, 0, 0] if abs(z[0]) < 0.9 else [0, 1, 0]); x /= np.linalg.norm(x)
        return o, x, np.cross(z, x), z
    def vertex(s, i): return s.pt(R(s.args(i)[1]))

# ----------------------------------------------------------------- B-spline
def bspl_basis(kn, p, u):
    n = len(kn) - p - 1
    u = min(max(u, kn[p]), kn[n] - 1e-12)
    N = np.zeros(n)
    for i in range(n):
        if kn[i] <= u < kn[i + 1]: N[i] = 1.0
    for d in range(1, p + 1):
        M = np.zeros(n)
        for i in range(n):
            a = 0.0
            if kn[i + d] - kn[i] > 0: a += (u - kn[i]) / (kn[i + d] - kn[i]) * N[i]
            if i + 1 < n and kn[i + d + 1] - kn[i + 1] > 0: a += (kn[i + d + 1] - u) / (kn[i + d + 1] - kn[i + 1]) * N[i + 1]
            M[i] = a
        N = M
    return N

def expand(mults, knots):
    out = []
    for m, k in zip(mults, knots): out += [k] * int(m)
    return np.array(out, float)

# ----------------------------------------------------------------- arestas
ANG = math.radians(15)

def sample_curve(S, cid, p0, p1, sense):
    t, a = S.E[cid]
    if t in ('SURFACE_CURVE', 'SEAM_CURVE'): return sample_curve(S, R(a[1]), p0, p1, sense)
    if t == 'LINE': return [p0, p1]
    if t in ('CIRCLE', 'ELLIPSE'):
        o, x, y, z = S.axis(R(a[1]))
        ra = a[2] * S.k; rb = (a[3] * S.k) if t == 'ELLIPSE' else ra
        ang = lambda p: math.atan2(((p - o) @ y) / rb, ((p - o) @ x) / ra)
        a0, a1 = ang(p0), ang(p1)
        if sense:
            sw = (a1 - a0) % (2 * math.pi)
        else:
            sw = -((a0 - a1) % (2 * math.pi))
        if abs(sw) < 1e-9 and np.linalg.norm(p0 - p1) < 1e-6: sw = 2 * math.pi if sense else -2 * math.pi
        n = max(2, int(math.ceil(abs(sw) / ANG)))
        if max(ra, rb) < 1.0: n = max(2, n // 2)
        pts = [o + x * ra * math.cos(a0 + sw * k / n) + y * rb * math.sin(a0 + sw * k / n) for k in range(n + 1)]
        pts[0], pts[-1] = p0, p1
        return pts
    if t in ('B_SPLINE_CURVE_WITH_KNOTS', 'COMPLEX'):
        if t == 'COMPLEX':
            P = a; bc = P.get('B_SPLINE_CURVE'); bk = P.get('B_SPLINE_CURVE_WITH_KNOTS'); rw = P.get('RATIONAL_B_SPLINE_CURVE')
            if not bc or not bk: return [p0, p1]
            deg = int(bc[0]); cps = [S.pt(R(r)) for r in bc[1]]
            kn = expand(bk[0], bk[1]); w = np.array(rw[0], float) if rw else np.ones(len(cps))
        else:
            deg = int(a[1]); cps = [S.pt(R(r)) for r in a[2]]
            kn = expand(a[6], a[7]); w = np.ones(len(cps))
        C = np.array(cps)
        us = np.linspace(kn[deg], kn[len(kn) - deg - 1], 64)
        def ev(u):
            N = bspl_basis(kn, deg, u) * w; return (N @ C) / N.sum()
        smp = np.array([ev(u) for u in us])
        i0 = int(np.argmin(np.linalg.norm(smp - p0, axis=1))); i1 = int(np.argmin(np.linalg.norm(smp - p1, axis=1)))
        closed = np.linalg.norm(p0 - p1) < 1e-6
        if closed:
            seq = list(range(i0, len(us))) + list(range(1, i0 + 1))
            if not sense: seq = seq[::-1]
        else:
            seq = list(range(i0, i1 + 1)) if i0 <= i1 else list(range(i0, i1 - 1, -1))
        uu = [us[k] for k in seq]
        # refina para ~24 pontos
        if len(uu) >= 2:
            fine = np.interp(np.linspace(0, len(uu) - 1, max(2, min(16, len(uu)))), np.arange(len(uu)), uu)
            pts = [ev(u) for u in fine]
        else:
            pts = [p0, p1]
        pts[0], pts[-1] = p0, p1
        return pts
    return [p0, p1]

def edge_pts(S, oe_id, cache):
    a = S.args(oe_id); ec = R(a[3]); orient = a[4][1] == 'T'
    if ec not in cache:
        ea = S.args(ec)
        p0, p1 = S.vertex(R(ea[1])), S.vertex(R(ea[2]))
        same = ea[4][1] == 'T'
        pts = sample_curve(S, R(ea[3]), p0, p1, same)
        cache[ec] = np.array(pts)
    pts = cache[ec]
    return pts if orient else pts[::-1]

# ----------------------------------------------------------------- superfícies
class Surf:
    def __init__(s, S, sid):
        t, a = S.E[sid]; s.t = t; s.k = S.k
        if t == 'COMPLEX': s.t = 'BSPL'; return
        if t in ('PLANE', 'CYLINDRICAL_SURFACE', 'CONICAL_SURFACE', 'SPHERICAL_SURFACE', 'TOROIDAL_SURFACE'):
            s.o, s.x, s.y, s.z = S.axis(R(a[1]))
        if t == 'CYLINDRICAL_SURFACE': s.r = a[2] * S.k
        elif t == 'CONICAL_SURFACE': s.r = a[2] * S.k; s.ta = math.tan(a[3] if abs(a[3]) < 1.6 else math.radians(a[3]))
        elif t == 'SPHERICAL_SURFACE': s.r = a[2] * S.k
        elif t == 'TOROIDAL_SURFACE': s.R = a[2] * S.k; s.r = a[3] * S.k
        elif t != 'PLANE': s.t = 'BSPL'
    periodic = property(lambda s: s.t in ('CYLINDRICAL_SURFACE', 'CONICAL_SURFACE', 'SPHERICAL_SURFACE', 'TOROIDAL_SURFACE'))
    def uv(s, P):
        q = P - s.o; X, Y, Z = q @ s.x, q @ s.y, q @ s.z
        if s.t == 'PLANE': return np.c_[X, Y]
        th = np.arctan2(Y, X)
        if s.t == 'CYLINDRICAL_SURFACE': return np.c_[th, Z]
        if s.t == 'CONICAL_SURFACE': return np.c_[th, Z]
        if s.t == 'SPHERICAL_SURFACE': return np.c_[th, np.arcsin(np.clip(Z / s.r, -1, 1))]
        if s.t == 'TOROIDAL_SURFACE':
            rho = np.hypot(X, Y) - s.R; return np.c_[th, np.arctan2(Z, rho)]
    def scale(s):
        """factor u,v -> comprimento (para Delaunay isotrópico)"""
        if s.t == 'CYLINDRICAL_SURFACE': return (s.r, 1.0)
        if s.t == 'CONICAL_SURFACE': return (max(s.r, 1.0), 1.0)
        if s.t == 'SPHERICAL_SURFACE': return (s.r, s.r)
        if s.t == 'TOROIDAL_SURFACE': return (s.R + s.r, s.r)
        return (1.0, 1.0)
    def xyz(s, U):
        u, v = U[:, 0], U[:, 1]
        cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
        rad = cu * s.x + su * s.y
        if s.t == 'PLANE': return s.o + u[:, None] * s.x + v[:, None] * s.y, np.tile(s.z, (len(u), 1))
        if s.t == 'CYLINDRICAL_SURFACE': return s.o + rad * s.r + v[:, None] * s.z, rad
        if s.t == 'CONICAL_SURFACE':
            rr = s.r + v * s.ta; n = rad - s.ta * s.z; n /= np.linalg.norm(n, axis=1)[:, None]
            return s.o + rad * rr[:, None] + v[:, None] * s.z, n
        if s.t == 'SPHERICAL_SURFACE':
            n = rad * np.cos(v)[:, None] + np.sin(v)[:, None] * s.z; return s.o + n * s.r, n
        if s.t == 'TOROIDAL_SURFACE':
            n = rad * np.cos(v)[:, None] + np.sin(v)[:, None] * s.z
            return s.o + rad * s.R + n * s.r, n

def unwrap_loop(U):
    U = U.copy(); U[:, 0] = np.unwrap(U[:, 0]); return U

def tess_face(S, fid, cache):
    a = S.args(fid); bounds = [R(b) for b in a[1]]; sid = R(a[2])
    sf = Surf(S, sid)
    loops3 = []
    for b in bounds:
        ba = S.args(b); el = R(ba[1]); ori = ba[2][1] == 'T'
        pts = []
        oes = [R(o) for o in S.args(el)[1]]
        if S.typ(el) == 'VERTEX_LOOP': continue
        for oe in oes:
            q = edge_pts(S, oe, cache)
            pts += list(q[:-1]) if pts == [] or True else []
        if not ori: pts = pts[::-1]
        if len(pts) >= 2: loops3.append(np.array(pts))
    if not loops3: return None, []
    edges = [np.vstack([L, L[:1]]) for L in loops3]
    if sf.t == 'BSPL':
        return tess_fallback(loops3), edges
    sc = sf.scale()
    # 2D
    L2 = [sf.uv(L) for L in loops3]
    if sf.periodic:
        L2 = [unwrap_loop(L) for L in L2]
        if sf.t == 'TOROIDAL_SURFACE' or sf.t == 'SPHERICAL_SURFACE':
            for L in L2: L[:, 1] = np.unwrap(L[:, 1]) if sf.t == 'TOROIDAL_SURFACE' else L[:, 1]
        wind = [round((L[-1, 0] - L[0, 0] + (np.arctan2(np.sin(L[0, 0] - L[-1, 0]), np.cos(L[0, 0] - L[-1, 0])))) / (2 * math.pi)) for L in L2]
        wl = [i for i, w in enumerate(wind) if w != 0]
        if wl:
            # faixa: laços que dão a volta completa
            th0 = min(L2[i][:, 0].min() for i in wl)
            polys = []
            band = []
            for i in wl:
                L = L2[i].copy()
                # fecha o laço com o primeiro ponto +-2pi
                L = np.vstack([L, L[:1] + [2 * math.pi * wind[i], 0]])
                if wind[i] < 0: L = L[::-1]
                # desloca para começar em th0..th0+2pi
                k0 = np.floor((L[0, 0] - th0) / (2 * math.pi)); L[:, 0] -= k0 * 2 * math.pi
                band.append(L)
            if len(band) == 2:
                A, B = band
                # cortar e recompor em [th0, th0+2pi]
                def recut(L):
                    L2_ = np.vstack([L[:-1] - [2 * math.pi, 0], L[:-1], L[:-1] + [2 * math.pi, 0]])
                    o = np.argsort(L2_[:, 0]); L2_ = L2_[o]
                    m = (L2_[:, 0] >= th0 - 1e-9) & (L2_[:, 0] <= th0 + 2 * math.pi + 1e-9)
                    R_ = L2_[m]
                    v0 = np.interp(th0, L2_[:, 0], L2_[:, 1]); v1 = np.interp(th0 + 2 * math.pi, L2_[:, 0], L2_[:, 1])
                    return np.vstack([[th0, v0], R_, [th0 + 2 * math.pi, v1]])
                A, B = recut(A), recut(B)
                outer = np.vstack([A, B[::-1]])
                holes = [L2[i] for i in range(len(L2)) if i not in wl]
                L2 = [outer] + holes
            else:
                return tess_fallback(loops3), edges
        # buracos/remendos: deslocar para o intervalo do exterior
        th_c = L2[0][:, 0].mean()
        for i in range(1, len(L2)):
            d = np.round((L2[i][:, 0].mean() - th_c) / (2 * math.pi)); L2[i][:, 0] -= d * 2 * math.pi
    # escala métrica
    M = [L * sc for L in L2]
    allb = np.vstack(M)
    span = allb.max(0) - allb.min(0); diag = float(np.hypot(*span)) + 1e-9
    step = max(1.0, diag / 10)
    # densificar fronteira
    Md = []
    for L in M:
        out = []
        for i in range(len(L)):
            p, q = L[i], L[(i + 1) % len(L)]
            n = max(1, int(math.ceil(np.linalg.norm(q - p) / step)))
            for k in range(n): out.append(p + (q - p) * k / n)
        Md.append(np.array(out))
    pts = np.vstack(Md)
    # pontos interiores para superfícies curvas
    if sf.t in ('SPHERICAL_SURFACE', 'TOROIDAL_SURFACE'):
        g = max(step, diag / 5)
        lo, hi = allb.min(0), allb.max(0)
        gx = np.arange(lo[0] + g / 2, hi[0], g); gy = np.arange(lo[1] + g / 2, hi[1], g)
        if len(gx) and len(gy) and len(gx) * len(gy) < 4000:
            G = np.array([[x, y] for x in gx for y in gy])
            ins = inside(G, Md)
            G = G[ins]
            if len(G):
                from scipy.spatial import cKDTree
                d, _ = cKDTree(pts).query(G); G = G[d > 0.45 * g]
                pts = np.vstack([pts, G])
    pts_u = np.unique(np.round(pts, 6), axis=0)
    if len(pts_u) < 3: return None, edges
    try:
        tri = Delaunay(pts_u)
    except Exception:
        return None, edges
    T = tri.simplices
    cen = pts_u[T].mean(1)
    keep = inside(cen, Md)
    # remove triângulos degenerados
    T = T[keep]
    U = pts_u / sc
    X, N = sf.xyz(U)
    return (X, N, T), edges

def inside(P, loops):
    c = np.zeros(len(P), int)
    for L in loops:
        if len(L) >= 3: c += Path(L).contains_points(P).astype(int)
    return (c % 2) == 1

def tess_fallback(loops3):
    """projecção num plano médio (B-splines e casos difíceis)"""
    A = np.vstack(loops3); c = A.mean(0)
    _, _, vt = np.linalg.svd(A - c); x, y, z = vt[0], vt[1], vt[2]
    L2 = [np.c_[(L - c) @ x, (L - c) @ y] for L in loops3]
    allp = np.vstack(L2); allx = np.vstack(loops3)
    try:
        tri = Delaunay(allp)
    except Exception:
        return None
    T = tri.simplices; keep = inside(allp[T].mean(1), L2)
    T = T[keep]
    # normais por vértice (média das faces)
    N = np.zeros_like(allx)
    for t_ in T:
        p0, p1, p2 = allx[t_]; n = np.cross(p1 - p0, p2 - p0)
        N[t_] += n
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    return (allx, N, T)

# ----------------------------------------------------------------- montagem
def solids_with_xf(S):
    """devolve [(brep_id, 4x4)] ; trata ITEM_DEFINED_TRANSFORMATION"""
    E = S.E
    def ax4(i):
        o, x, y, z = S.axis(i); M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, o; return M
    # rep -> itens
    rep_items = {}
    for i, (t, a) in E.items():
        if t in ('SHAPE_REPRESENTATION', 'ADVANCED_BREP_SHAPE_REPRESENTATION', 'MANIFOLD_SURFACE_SHAPE_REPRESENTATION', 'FACETED_BREP_SHAPE_REPRESENTATION'):
            rep_items[i] = [R(r) for r in a[1] if r]
    # relações: child -> [(parent, M)]
    up = {}
    links = []
    for i, (t, a) in E.items():
        if t == 'COMPLEX' and 'REPRESENTATION_RELATIONSHIP' in a:
            rr = a['REPRESENTATION_RELATIONSHIP']; r1, r2 = R(rr[2]), R(rr[3])
            M = np.eye(4)
            if 'REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION' in a:
                idt = R(a['REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION'][0])
                ia = S.args(idt); A1, A2 = ax4(R(ia[2])), ax4(R(ia[3]))
                M = A2 @ np.linalg.inv(A1)
                up.setdefault(r1, []).append((r2, M))
            else:
                links.append((r1, r2))
        elif t == 'SHAPE_REPRESENTATION_RELATIONSHIP':
            links.append((R(a[2]), R(a[3])))
    # ligações sem transformação: brep_rep <-> shape_rep (identidade, ambos os sentidos se o pai não tiver up)
    for r1, r2 in links:
        if r1 in up or r2 in up:
            # o que já tem 'up' é o 'shape rep' do componente
            if r1 in up and r2 not in up: up.setdefault(r2, []).append((r1, np.eye(4)))
            elif r2 in up and r1 not in up: up.setdefault(r1, []).append((r2, np.eye(4)))
        else:
            # sem montagem: liga o brep ao shape rep
            a_, b_ = (r2, r1) if E[r2][0] == 'ADVANCED_BREP_SHAPE_REPRESENTATION' else (r1, r2)
            up.setdefault(a_, []).append((b_, np.eye(4)))
    def paths(rep, seen=()):
        if rep not in up or rep in seen: return [np.eye(4)]
        out = []
        for par, M in up[rep]:
            for P in paths(par, seen + (rep,)): out.append(P @ M)
        return out
    res = []
    for rep, items in rep_items.items():
        for it in items:
            if E[it][0] in ('MANIFOLD_SOLID_BREP', 'BREP_WITH_VOIDS', 'SHELL_BASED_SURFACE_MODEL'):
                for M in paths(rep): res.append((it, M))
    # sem duplicados idênticos
    uniq = []
    for it, M in res:
        if not any(it == j and np.allclose(M, N) for j, N in uniq): uniq.append((it, M))
    return uniq

def colors(S):
    """face/sólido -> rgb"""
    col = {}
    E = S.E
    def find_rgb(i, d=0):
        if d > 8: return None
        t, a = E[i]
        if t == 'COLOUR_RGB': return tuple(a[1:4])
        if t == 'DRAUGHTING_PRE_DEFINED_COLOUR':
            return {'black': (0.1, 0.1, 0.1), 'white': (1, 1, 1), 'red': (1, 0, 0), 'green': (0, 1, 0), 'blue': (0, 0, 1),
                    'yellow': (1, 1, 0), 'magenta': (1, 0, 1), 'cyan': (0, 1, 1)}.get(a[0][1], None)
        def walk(v):
            if isinstance(v, tuple) and v and v[0] == 'ref': return find_rgb(v[1], d + 1)
            if isinstance(v, list):
                for w in v:
                    r = walk(w)
                    if r: return r
            if isinstance(v, tuple) and v and v[0] == 'typed': return walk(v[2])
            return None
        return walk(a if t != 'COMPLEX' else list(a.values()))
    for i, (t, a) in E.items():
        if t in ('STYLED_ITEM', 'OVER_RIDING_STYLED_ITEM'):
            item = R(a[2]); rgb = find_rgb(i) if False else None
            for psa in a[1]:
                rgb = find_rgb(R(psa))
                if rgb: break
            if rgb: col[item] = rgb
    return col

def faces_of(S, brep):
    t, a = S.E[brep]
    shells = [R(a[1])]
    if t == 'BREP_WITH_VOIDS': shells += [R(x) for x in a[2]]
    if t == 'SHELL_BASED_SURFACE_MODEL': shells = [R(x) for x in a[1]]
    out = []
    for sh in shells:
        tt, aa = S.E[sh]
        if tt == 'ORIENTED_CLOSED_SHELL': sh = R(aa[2]); aa = S.args(sh)
        out += [R(f) for f in aa[1]]
    return out

def run(fn, scale):
    S = Step(fn, scale)
    col = colors(S)
    cache = {}
    res = []
    for brep, M in solids_with_xf(S):
        bc = col.get(brep)
        groups = {}
        edges = []
        nbad = 0
        for f in faces_of(S, brep):
            try:
                tris, ed = tess_face(S, f, cache)
            except Exception as e:
                nbad += 1; continue
            c = col.get(f, bc)
            if tris is not None and len(tris[2]): groups.setdefault(c, []).append(tris)
            edges += ed
        Rm, tv = M[:3, :3], M[:3, 3]
        gl = []
        for c, fl in groups.items():
            P, N, T, off = [], [], [], 0
            for X, Nn, Tt in fl:
                P.append(X); N.append(Nn); T.append(Tt + off); off += len(X)
            gl.append(dict(c=c, P=np.vstack(P) @ Rm.T + tv, N=np.vstack(N) @ Rm.T, T=np.vstack(T)))
        E2 = [e @ Rm.T + tv for e in edges]
        res.append(dict(brep=brep, groups=gl, edges=E2, bad=nbad, color=bc))
    return res

if __name__ == '__main__':
    fn, k = sys.argv[1], float(sys.argv[2])
    r = run(fn, k)
    for s in r:
        nt = sum(len(g['T']) for g in s['groups'])
        allp = np.vstack([g['P'] for g in s['groups']]) if s['groups'] else np.zeros((1, 3))
        print('sólido', s['brep'], 'tri', nt, 'vert', sum(len(g['P']) for g in s['groups']), 'falhas', s['bad'], 'cores', [g['c'] for g in s['groups']],
              'bbox', np.round(allp.min(0), 1), np.round(allp.max(0), 1))
