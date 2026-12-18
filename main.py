import os
import sys

# Futoshiki solver: bitmask domains + queue propagation + hidden singles + MRV.
# Domain of a cell is an int; bit v (1..N) set means value v is possible.
# Propagation: a singleton leaves its row/column; an inequality a < b trims
# a below b's largest possible value and b above a's smallest, through empty
# cells too. When the queue drains, hidden singles (a value fitting in only
# one cell of a row/column) are assigned and propagation resumes. Search
# branches on the cell with fewest candidates, smallest value first.

_cache = {}
_POP = [bin(i).count("1") for i in range(512)]
_LO = [0] + [(i & -i).bit_length() - 1 for i in range(1, 512)]
_HI = [0] + [i.bit_length() - 1 for i in range(1, 512)]


def _tables(n):
    t = _cache.get(n)
    if t is not None:
        return t
    peers = []
    for r in range(n):
        for c in range(n):
            ps = []
            base = r * n
            for k in range(n):
                if k != c:
                    ps.append(base + k)
                if k != r:
                    ps.append(k * n + c)
            peers.append(tuple(ps))
    units = []
    for r in range(n):
        units.append(tuple(r * n + c for c in range(n)))
    for c in range(n):
        units.append(tuple(r * n + c for r in range(n)))
    full = (1 << (n + 1)) - 2  # bits 1..n
    # above[x]: bits > x ; below[x]: bits < x
    above = [full & ~((1 << (x + 1)) - 1) for x in range(n + 2)]
    below = [((1 << x) - 1) & full for x in range(n + 2)]
    t = (peers, units, above, below)
    _cache[n] = t
    return t


def _propagate(dom, stack, inq, ctx):
    peers, units, above, below, gt, lt = ctx
    while True:
        while stack:
            a = stack.pop()
            inq[a] = 0
            d = dom[a]
            if d & (d - 1) == 0:
                nd = ~d
                for p in peers[a]:
                    dp = dom[p]
                    if dp & d:
                        dp &= nd
                        if dp == 0:
                            for c in stack:
                                inq[c] = 0
                            return False
                        dom[p] = dp
                        if not inq[p]:
                            inq[p] = 1
                            stack.append(p)
            mask = above[_LO[d]]
            for b in gt[a]:
                db = dom[b]
                nb = db & mask
                if nb != db:
                    if nb == 0:
                        for c in stack:
                            inq[c] = 0
                        return False
                    dom[b] = nb
                    if not inq[b]:
                        inq[b] = 1
                        stack.append(b)
            mask = below[_HI[d]]
            for b in lt[a]:
                db = dom[b]
                nb = db & mask
                if nb != db:
                    if nb == 0:
                        for c in stack:
                            inq[c] = 0
                        return False
                    dom[b] = nb
                    if not inq[b]:
                        inq[b] = 1
                        stack.append(b)
        # Hidden singles: value present in exactly one cell of a unit.
        found = False
        for unit in units:
            once = 0
            twice = 0
            for a in unit:
                d = dom[a]
                twice |= once & d
                once |= d
            hidden = once & ~twice
            while hidden:
                bit = hidden & -hidden
                hidden ^= bit
                for a in unit:
                    if dom[a] & bit:
                        if dom[a] != bit:
                            dom[a] = bit
                            if not inq[a]:
                                inq[a] = 1
                                stack.append(a)
                            found = True
                        break
        if not found:
            return True


def _search(dom, stack, inq, ctx):
    if not _propagate(dom, stack, inq, ctx):
        return None
    best = -1
    best_cnt = 99
    for i, d in enumerate(dom):
        if d & (d - 1):
            cnt = _POP[d]
            if cnt < best_cnt:
                best_cnt = cnt
                best = i
                if cnt == 2:
                    break
    if best < 0:
        return dom
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        nd = dom[:]
        nd[best] = bit
        inq[best] = 1
        r = _search(nd, [best], inq, ctx)
        if r is not None:
            return r
    return None


def solve_one(n, givens, ineq):
    peers, units, above, below = _tables(n)
    m = n * n
    gt = [[] for _ in range(m)]  # gt[a]: cells that must be > a
    lt = [[] for _ in range(m)]  # lt[a]: cells that must be < a
    for a, b in ineq:
        gt[a].append(b)
        lt[b].append(a)
    # Longest inequality chains give hard lower/upper bounds per cell.
    lo = [1] * m
    hi = [n] * m
    for _ in range(n):
        changed = False
        for a, b in ineq:
            if lo[b] < lo[a] + 1:
                lo[b] = lo[a] + 1
                changed = True
            if hi[a] > hi[b] - 1:
                hi[a] = hi[b] - 1
                changed = True
        if not changed:
            break
    dom = [0] * m
    stack = []
    inq = bytearray(m)
    for i in range(m):
        g = givens[i]
        if g:
            dom[i] = 1 << g
            inq[i] = 1
            stack.append(i)
        else:
            dom[i] = (1 << (hi[i] + 1)) - (1 << lo[i])
    ctx = (peers, units, above, below, gt, lt)
    sol = _search(dom, stack, inq, ctx)
    return [_HI[d] for d in sol]


def main():
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as f:
            data = f.read()
        stem = name[:-3] if name.endswith(".in") else name
        out_path = "/output/" + stem + ".out"
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if not nums:
        return
    pos = 1
    out_lines = []
    for _ in range(nums[0]):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        ineq = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos], nums[pos + 1], nums[pos + 2], nums[pos + 3]
            pos += 4
            ineq.append((r1 * n + c1, r2 * n + c2))
        sol = solve_one(n, givens, ineq)
        for r in range(n):
            out_lines.append(" ".join(map(str, sol[r * n:(r + 1) * n])))
    text = "\n".join(out_lines) + "\n"
    if out_path is not None:
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
