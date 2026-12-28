import {graph, certificate, degreeBound} from "./exceptional_primes.mjs";

function check(ok) {
  if (!ok) throw new Error("E25 check failed");
}
function reject(f) {
  try { f(); } catch (e) { check(e instanceof RangeError); return; }
  throw new Error("invalid input accepted");
}
reject(() => certificate([[5],[15]],2));
reject(() => certificate([[4],[8]],2));
reject(() => certificate([[3]],0));
reject(() => graph([2]));
check(graph([6,10]).components === 2);
check(graph([6,10,15]).degree === 4n);
check(graph([9,15]).degree === 12n);
check(certificate([[6],[10]],2).lower === 2n);
const apery = certificate([[5],[7],[9],[11],[13]],2);
check(apery.total === 15n && apery.kept === 10n && apery.lower === 24n);

// Exact model in Q(sqrt(2),sqrt(3),sqrt(5),sqrt(13)).
// Basis indices are subsets. Multiplication on basis lines is XOR.
// Each auxiliary space is a separate quadratic subfield.
// Independent brute force over all admissible sets of discarded fields.
for (let k=1; k<=7; ++k) {
  let worst = Infinity;
  for (let i=0; i<32; ++i) {
    const lost = [1,2,2,4,5].filter((_,j) => i & (1<<j));
    if (lost.length>=k) continue;
    const b = lost.reduce((x,y) => x+y,0);
    worst = Math.min(worst, k*(15-b)+Math.max(0,1+b-k));
  }
  check(degreeBound([2,3,3,5,6],k).lower===BigInt(worst));
}
let cases = 0, sharp = 0;
for (let mask=1; mask<65536; ++mask) {
  const v = [];
  for (let i=0; i<16; ++i) if (mask & (1<<i)) v.push(i);
  const k = v.length;

  // Four quadratic fields. Test the theorem also for abstract degrees.
  const model = degreeBound([2,2,2,2],k).lower;
  const span = new Set(v);
  let exceptional = 0;
  for (const bit of [1,2,4,8]) {
    const shifted = v.map(i => i^bit);
    if (shifted.some(i => mask & (1<<i))) exceptional++;
    for (const i of shifted) span.add(i);
  }
  check(exceptional <= k-1 && BigInt(span.size)>=model);
  if (BigInt(span.size)===model) sharp++;
  cases++;
}
console.log(JSON.stringify({apery,cases,sharp}, (_,x) => typeof x==="bigint" ? String(x) : x, 2));
