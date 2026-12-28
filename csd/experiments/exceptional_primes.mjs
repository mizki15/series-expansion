// E25-E26. Standalone ES module, exact BigInt arithmetic, no dependencies.
// Input blocks are lists of moduli > 2. Weights disappear after normalizing.
// "ell" is a proved lower bound supplied by the caller, NOT a numerical estimate.
function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

function integer(x) {
  if (typeof x === "bigint") return x;
  if (!Number.isSafeInteger(x)) throw new TypeError("expected a safe integer or BigInt");
  return BigInt(x);
}

function phi(n) {
  let z = n;
  for (let p = 2n; p*p <= n; p += p === 2n ? 1n : 2n) {
    if (n % p) continue;
    z -= z / p;
    while (n % p === 0n) n /= p;
  }
  return n > 1n ? z - z/n : z;
}

export function graph(moduli) {
  if (!moduli.length) throw new RangeError("empty block");
  let parts = [];
  for (const m of moduli) {
    let q = integer(m);
    if (q < 3n) throw new RangeError("modulus below 3");
    const next = [];
    for (const a of parts) {
      const g = gcd(q, a);
      if (g > 2n) q = q/g*a;
      else next.push(a);
    }
    parts = [...next, q];
  }
  const level = parts.reduce((a,b) => a/gcd(a,b)*b, 1n);
  const degree = parts.reduce((a,b) => a*(phi(b)/2n), 1n);
  // Q(mu_2m) = Q(mu_m) if m is odd.
  const conductorBound = level % 4n === 2n ? level/2n : level;
  return {level, conductorBound, degree, components: parts.length};
}

export function certificate(blocks, ell) {
  const k = integer(ell);
  if (!blocks.length || k < 1n) throw new RangeError("empty family or invalid rank");
  const graphs = blocks.map(graph);
  let level = 1n;
  for (const g of graphs) {
    if (gcd(level, g.conductorBound) !== 1n)
      throw new RangeError("different blocks must have coprime reduced levels");
    level *= g.conductorBound;
  }
  return {graphs, ...degreeBound(graphs.map(g => g.degree), k)};
}

// Requires a jointly linearly disjoint family, with the exceptional-prime
// guarantee in the note (or a direct-product Galois group).
export function degreeBound(degrees, ell) {
  const k = integer(ell);
  if (!degrees.length || k < 1n) throw new RangeError("empty family or invalid rank");
  const sizes = degrees.map(x => {
    const d = integer(x);
    if (d<1n) throw new RangeError("invalid degree");
    return d-1n;
  }).sort((a,b) => a>b ? -1 : a<b ? 1 : 0);
  const total = 1n + sizes.reduce((a,b) => a+b, 0n);
  let lost = 0n;
  for (let i=0; i<sizes.length && BigInt(i)<k-1n; ++i) lost += sizes[i];
  const kept = total-lost;
  const recovery = lost+1n>k ? lost+1n-k : 0n;
  return {ell:k, total, kept, recovery, lower:k*kept+recovery};
}
