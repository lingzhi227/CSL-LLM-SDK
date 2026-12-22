import struct, sys, glob, os, collections
def sections(p):
    d = open(p, "rb").read()
    is64 = d[4] == 2
    if is64:
        shoff = struct.unpack_from("<Q", d, 40)[0]
        es, n, si = struct.unpack_from("<HHH", d, 58)
        f = "<IIQQQQIIQQ"
    else:
        shoff = struct.unpack_from("<I", d, 32)[0]
        es, n, si = struct.unpack_from("<HHH", d, 46)
        f = "<IIIIIIIIII"
    S = [struct.unpack_from(f, d, shoff + i * es) for i in range(n)]
    names = d[S[si][4]:S[si][4] + S[si][5]]
    o = {}
    for s in S:
        nm = names[s[0]:names.index(b"\0", s[0])].decode()
        o[nm] = (s[3], s[5], s[2] & 2 != 0, b"" if s[1] == 8 else d[s[4]:s[4] + s[5]])
    return o
a, b = sys.argv[1:3]
diff = collections.Counter()
bad = []
n = 0
for p in sorted(glob.glob(a + "/bin/*.elf")):
    q = b + "/bin/" + os.path.basename(p)
    n += 1
    x, y = sections(p), sections(q)
    if set(x) != set(y):
        bad.append((os.path.basename(p), "sections", set(x) ^ set(y)))
        continue
    for k in x:
        if x[k] != y[k]:
            diff[k + (" (in PE memory)" if x[k][2] else " (not in PE memory)")] += 1
            if x[k][2]:
                bad.append((os.path.basename(p), k, x[k][:2], y[k][:2], sum(u != v for u, v in zip(x[k][3], y[k][3]))))
print(n, "programs; sections that differ:", dict(diff))
print("differences in what is loaded:", len(bad), bad[:6])
