"""Sum of divisors sigma(X) for up to 128 integers X < 2^62, as fast as
pure Python allows.

Strategy per number (memoised across duplicates):
  1. strip the factor 2 by bit tricks;
  2. strip odd prime factors below 1000 with one gcd against their
     primorial (C speed), descending into prime chunks only on a hit;
  3. perfect-square shortcut via isqrt (prime squares near 2^31 would
     otherwise cost a full Pollard-rho search), plus cube / fifth-power
     checks (the only odd perfect powers a leftover coprime to the
     primes below 1000 can still be, since 1009^7 > 2^62);
  4. deterministic Miller-Rabin for < 2^64 (Sinclair's seven bases;
     fewer bases below published thresholds);
  5. a short Fermat probe for close prime pairs;
  6. Pollard's rho with Brent's cycle search, gcd batched every 32
     steps, retrying with the next polynomial constant whenever a
     search closes without a factor (x^2 + 1 from 2 does that on some
     inputs), recursing on both parts of every split.

sigma is then the product of (p^(e+1) - 1) / (p - 1) over the prime
factorisation, in exact integer arithmetic.
"""

from math import gcd, isqrt
from os import environ, listdir, path

# Odd primes below 1000, sieved once at start-up, grouped into chunks
# whose products stay modest so a hit can be localised by gcd descent.
def _small_prime_chunks():
    limit = 1000
    sieve = bytearray(b"\x01") * limit
    sieve[0:2] = b"\x00\x00"
    for i in range(2, isqrt(limit) + 1):
        if sieve[i]:
            sieve[i * i:limit:i] = b"\x00" * ((limit - 1 - i * i) // i + 1)
    chunks = []
    primes = []
    product = 1
    for p in range(3, limit, 2):
        if sieve[p]:
            primes.append(p)
            product *= p
            if product.bit_length() > 220:
                chunks.append((product, primes))
                primes = []
                product = 1
    if primes:
        chunks.append((product, primes))
    primorial = 1
    for chunk_product, _ in chunks:
        primorial *= chunk_product
    return primorial, chunks


_PRIMORIAL, _CHUNKS = _small_prime_chunks()

# Deterministic Miller-Rabin base sets by size (published thresholds):
# first five primes decide n < 2,152,302,898,747; first seven primes
# decide n < 341,550,071,728,321; Sinclair's set decides n < 2^64.
_BASES_SMALL = (2, 3, 5, 7, 11)
_BASES_MID = (2, 3, 5, 7, 11, 13, 17)
_BASES_BIG = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def _is_prime(n):
    """Deterministic primality for odd n >= 3 coprime to small primes."""
    if n < 2152302898747:
        bases = _BASES_SMALL
    elif n < 341550071728321:
        bases = _BASES_MID
    else:
        bases = _BASES_BIG
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    nm1 = n - 1
    for a in bases:
        a %= n
        if a == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == nm1:
                break
        else:
            return False
    return True


def _brent_split(n):
    """One non-trivial factor of composite n via Pollard-Brent.

    Deterministic: start 2, polynomial x^2 + c with c = 1, 2, 3, ...
    until a search actually splits n.  The gcd is batched every 40
    steps (measured fastest locally: less overshoot than 128, fewer
    gcd calls than 8/16), the difference product is reduced every two
    steps instead of every step, and the block-advance loop is
    unrolled by two; together about 4% faster than the plain form on
    2^31-scale semiprimes measured beside it.
    """
    c = 1
    while True:
        y = 2
        g = 1
        r = 1
        ys = 2
        x = 2
        while g == 1:
            x = y
            i = r
            while i >= 2:
                y = (y * y + c) % n
                y = (y * y + c) % n
                i -= 2
            if i:
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                lim = r - k
                if lim > 40:
                    lim = 40
                i = 0
                while i < lim:
                    y = (y * y + c) % n
                    d = x - y
                    y = (y * y + c) % n
                    q = q * d * (x - y) % n
                    i += 2
                g = gcd(q, n)
                k += 40
            r <<= 1
        if g == n:
            # The batch caught both factors (or the cycle closed):
            # walk the last batch step by step to isolate one factor.
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def _factor_leftover(m, factors):
    """Factor m (odd, coprime to every prime below 1000) into factors."""
    stack = [m]
    while stack:
        m = stack.pop()
        if m == 1:
            continue
        root = isqrt(m)
        if root * root == m:
            # Factor the root once, then double its exponents.
            sub = {}
            _factor_leftover(root, sub)
            for p, e in sub.items():
                factors[p] = factors.get(p, 0) + 2 * e
            continue
        if _is_prime(m):
            factors[m] = factors.get(m, 0) + 1
            continue
        # Odd perfect powers: only cubes and fifth powers are possible
        # for a leftover whose prime factors are all >= 1009.
        powered = False
        for e in (3, 5):
            r = round(m ** (1.0 / e))
            for cand in (r - 2, r - 1, r, r + 1, r + 2):
                if cand > 1 and cand ** e == m:
                    sub = {}
                    _factor_leftover(cand, sub)
                    for p, exp in sub.items():
                        factors[p] = factors.get(p, 0) + e * exp
                    powered = True
                    break
            if powered:
                break
        if powered:
            continue
        # Fermat probe: a handful of steps catches close prime pairs
        # (difference up to a few hundred thousand near 2^62) that rho
        # would otherwise spend tens of milliseconds on.
        a = root
        split = None
        for _ in range(8):
            a += 1
            b2 = a * a - m
            b = isqrt(b2)
            if b * b == b2:
                split = (a - b, a + b)
                break
        if split is None:
            g = _brent_split(m)
            split = (g, m // g)
        stack.append(split[0])
        stack.append(split[1])


def sigma(x):
    """Sum of all positive divisors of x, exact."""
    factors = {}
    n = x
    if n % 2 == 0:
        e = (n & -n).bit_length() - 1
        factors[2] = e
        n >>= e
    if n > 1:
        hit = gcd(n, _PRIMORIAL)
        if hit > 1:
            for chunk_product, primes in _CHUNKS:
                if gcd(hit, chunk_product) == 1:
                    continue
                for p in primes:
                    if hit % p == 0:
                        e = 0
                        while n % p == 0:
                            n //= p
                            e += 1
                        factors[p] = e
                        if n == 1:
                            break
                if n == 1:
                    break
        if n > 1:
            _factor_leftover(n, factors)
    total = 1
    for p, e in factors.items():
        total *= (pow(p, e + 1) - 1) // (p - 1)
    return total


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    with open(path.join(in_dir, name), "rb") as fh:
        data = fh.read().split()
    count = int(data[0])
    cache = {}
    lines = []
    for token in data[1:1 + count]:
        x = int(token)
        value = cache.get(x)
        if value is None:
            value = sigma(x)
            cache[x] = value
        lines.append(str(value))
    out_name = name[:-3] + ".out"
    with open(path.join(out_dir, out_name), "w") as fh:
        fh.write("\n".join(lines))
        fh.write("\n")


if __name__ == "__main__":
    main()
