import os
import sys


# One 32-bit row per saturation level. Multiplication repeats a vertex
# mask in every row, so a single intersection can update all its bits.
ROW = (1 << 32) - 1
ROWS = ((1 << 1024) - 1) // ROW
RESTART_AFTER = 128


def chromatic(adj, pivot=None, limit=32):
    """Exact DSATUR search. The current upper bound is limit + 1."""
    n = len(adj)
    degrees = list(map(int.bit_count, adj))
    order = sorted(range(n), key=degrees.__getitem__, reverse=True)
    if not degrees[order[0]]:
        return 1
    if pivot is not None:
        order.sort(key=lambda v: (adj[v] & adj[pivot]).bit_count(), reverse=True)
        order.insert(0, pivot)

    # A clique fixes distinct colors up to renaming. For each color keep
    # the union of the neighborhoods of the vertices assigned to it.
    candidates = left = (1 << n) - 1
    blocked = []
    for v in order:
        if candidates >> v & 1:
            blocked.append(adj[v])
            left ^= 1 << v
            candidates &= adj[v]
            if not candidates:
                break
    lower = len(blocked)
    if not left or lower > limit:
        return lower

    # Vertex v lives at bit 32*s + v if it sees s different colors.
    levels = left
    for mask in blocked:
        move = levels & (mask * ROWS)
        # Adding move * (2**32 - 1) removes these bits and adds them
        # one row higher. Each vertex occupies exactly one row.
        levels += move * ROW
    conflicts = 0
    seen = set()

    def search(levels, used):
        nonlocal limit, lower, conflicts
        if not levels:
            # From now on, only look for strictly better colorings.
            limit = used - 1
            return
        top = levels.bit_length() - 1
        sat = top >> 5
        v = top & 31
        if sat >= limit:
            conflicts += 1
            if conflicts == RESTART_AFTER and pivot is None:
                # Restart once around the blocked vertex. Retain the upper
                # bound and let the restarted search prove the exact answer.
                lower = chromatic(adj, v, limit)
                limit = lower - 1
            return

        bit = 1 << v
        levels ^= 1 << top
        mask = adj[v]
        choices = used - sat
        if choices:
            if conflicts >= RESTART_AFTER and choices > 1:
                # Modulo 2**32 - 1 folds the disjoint rows into one.
                # Only the restrictions on uncolored vertices matter,
                # and a permutation of the colors gives the same problem.
                live = (levels % ROW) | bit
                # A previous visit has already searched a limit at least
                # as high. No ancestor can have the same set of live vertices.
                key = live, tuple(sorted(old & live for old in blocked))
                if key in seen:
                    return
                seen.add(key)

            for i in range(used):
                old = blocked[i]
                if old & bit:
                    continue
                # Only neighbors that did not already see color i move up.
                move = levels & ((mask & ~old) * ROWS)
                blocked[i] = old | mask
                search(levels + move * ROW, used)
                blocked[i] = old
                if used > limit or lower > limit:
                    return
                choices -= 1
                if not choices:
                    break

        # All unused colors are equivalent.
        if used < limit:
            move = levels & (mask * ROWS)
            blocked.append(mask)
            search(levels + move * ROW, used + 1)
            blocked.pop()

    search(levels, lower)
    return limit + 1


def main():
    src = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    dst = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    name = next(f for f in os.listdir(src) if f.endswith('.in'))
    with open(src + '/' + name, 'rb') as f:
        lines = f.read().decode().split('\n')
    # Both spellings share one mask, setting the two symmetric matrix bits.
    starts = [1 << (32 * i) for i in range(32)]
    labels = list(map(str, range(32)))
    edges = {}
    for i, a in enumerate(labels):
        base = starts[i]
        for j in range(i):
            b = labels[j]
            edges[a + ' ' + b] = edges[b + ' ' + a] = (base << j) | (starts[j] << i)
    answers = []
    p = 1
    for _ in range(int(lines[0])):
        n, m = map(int, lines[p].split())
        p += 1
        matrix = 0
        for line in lines[p:p + m]:
            matrix |= edges[line]
        p += m
        rows = matrix.to_bytes(n * 4, sys.byteorder)
        adj = memoryview(rows).cast('I').tolist()
        if sys.byteorder == 'big':
            adj.reverse()
        answers.append(str(chromatic(adj)))
    with open(dst + '/' + name[:-3] + '.out', 'w', newline='\n') as f:
        f.write('\n'.join(answers) + '\n')


if __name__ == '__main__':
    main()
    # All file handles are closed. No interpreter cleanup is needed.
    os._exit(0)
