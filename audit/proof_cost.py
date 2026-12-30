"""Compare the repo's own IPA prover, timed for real, with the operation count crypto_bench.py charges for that step."""
import os, secrets, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import crypto_bench as c

N = 2048
G, H = ([c.hash_to_point(b"%c%d" % (t, i)) for i in range(N)] for t in b"GH")
U = c.hash_to_point(b"U")
rand = lambda n: [secrets.randbelow(c.RISTRETTO_Q) for _ in range(n)]
s = [c.int_to_scalar(x) for x in rand(N)]
t = time.perf_counter(); c.msm_ristretto(s, G); unit = (time.perf_counter() - t) / N
print(f"one scalar multiplication: {unit * 1e6:.0f} us (single thread)")
for n in (256, 1024, 2048):
    a, b = rand(n), rand(n)
    t = time.perf_counter(); proof = c.ipa_prove(G[:n], H[:n], U, a, b); dt = time.perf_counter() - t
    P = c.msm_ristretto([c.int_to_scalar(x) for x in a + b + [sum(x * y for x, y in zip(a, b))]], G[:n] + H[:n] + [U])
    assert c.ipa_verify(G[:n], H[:n], U, P, proof), "proof did not verify"
    print(f"n={n:5d}  prover {dt:5.2f} s = {dt / unit / n:.1f} scalar mults per element; crypto_bench.py charges 0.5")
