"""Tessela os STEP dos fabricantes e grava meshes.json (para o site) com malha quantizada em base64.
python3 -I build_mesh.py <pasta_CADs_extraidos> <saida.json>
"""
import sys, json, base64, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step_tess as st

FILES = [('c-1618002-7-m-3d.stp', 1.0), ('orionjr2_mechanical.step', 25.4), ('JLLN-110-200A.stp', 25.4)]
Q = 0.01   # mm por unidade int16

def b64(a): return base64.b64encode(a.tobytes()).decode()

def build(path, k):
    res = st.run(path, k)
    # descarta sólidos totalmente dentro de outro (peças interiores invisíveis)
    bbs = []
    for s in res:
        P = np.vstack([g['P'] for g in s['groups']]); bbs.append((P.min(0), P.max(0)))
    keep = []
    for i, s in enumerate(res):
        lo, hi = bbs[i]
        inside = any(j != i and np.all(lo >= bbs[j][0] - 0.5) and np.all(hi <= bbs[j][1] + 0.5) for j in range(len(res)))
        if not inside: keep.append(s)
    P, N, T, off = [], [], [], 0
    E = set()
    for s in keep:
        for g in s['groups']:
            P.append(g['P']); N.append(g['N']); T.append(g['T'] + off); off += len(g['P'])
        for e in s['edges']:
            q = np.round(e / Q).astype(int)
            for a, b in zip(q[:-1], q[1:]):
                if (a == b).all(): continue
                key = tuple(a) + tuple(b) if tuple(a) < tuple(b) else tuple(b) + tuple(a)
                E.add(key)
    P = np.vstack(P); N = np.vstack(N); T = np.vstack(T)
    # orientação consistente não é precisa (o visualizador ilumina as duas faces)
    Pq = np.round(P / Q).astype(np.int16)
    Nq = np.round(np.nan_to_num(N) * 127).astype(np.int8)
    It = (T.astype(np.uint16) if len(P) < 65536 else T.astype(np.uint32))
    Eq = np.array(sorted(E), dtype=np.int16).reshape(-1)
    lo, hi = P.min(0), P.max(0)
    return dict(q=Q, nv=len(P), nt=len(T), ne=len(Eq) // 6, i32=int(len(P) >= 65536),
                v=b64(Pq), n=b64(Nq), i=b64(It), e=b64(Eq), lo=[round(x, 2) for x in lo], hi=[round(x, 2) for x in hi])

if __name__ == '__main__':
    import os
    d, out = sys.argv[1], sys.argv[2]
    M = {}
    for fn, k in FILES:
        p = os.path.join(d, fn)
        M[fn] = build(p, k)
        print(fn, M[fn]['nv'], 'vért', M[fn]['nt'], 'tri', M[fn]['ne'], 'arestas', M[fn]['lo'], M[fn]['hi'])
    json.dump(M, open(out, 'w'), separators=(',', ':'))
    print('%.0f KB' % (os.path.getsize(out) / 1024))
