# Bounding local-energy error from MPS walker truncation

A per-walker bound is possible, but **bond dimensions alone do not determine it**. The relevant quantities are the walker’s state-norm error, its overlap with the trial, and the trial’s energy residual. The local-energy error has **no definite sign**, and opposite signs across walkers do not guarantee cancellation.

**Setup.** Hold the finite-bond MPS trial $|T\rangle$ fixed. Let $|\phi\rangle$ be an exact Slater-determinant walker and $|\widetilde\phi\rangle$ its truncated MPS representation. Normalize $|T\rangle$ and $|\phi\rangle$, and use a consistent overall scale and phase for the truncated walker when defining its error:

$$
|e\rangle=|\widetilde\phi\rangle-|\phi\rangle,
\qquad \|e\|\leq\eta.
$$

The truncated walker need not be normalized. Its local energy is scale-independent, but $\eta$ and the overlap in the bound must use the same scale.

For a Hermitian Hamiltonian,

$$
E_L=\frac{\langle T|H|\phi\rangle}{\langle T|\phi\rangle},
\qquad
\widetilde E_L=
\frac{\langle T|H|\widetilde\phi\rangle}
     {\langle T|\widetilde\phi\rangle}.
$$

These equal the walker-bra expressions used in the real-valued Hubbard implementation. For complex states, the two conventions are complex conjugates. Assume the relevant overlaps are nonzero.

**The exact error identity** follows by subtracting these ratios:

$$
\boxed{
\widetilde E_L-E_L
=
\frac{\langle T|(H-\widetilde E_L)|e\rangle}
     {\langle T|\phi\rangle}.
}
$$

Truncation changes both numerator and denominator. Their errors partially cancel; the remaining error depends on the direction of the discarded state, not just its norm.

Define the trial energy and variance,

$$
E_T=\langle T|H|T\rangle,
\qquad
\sigma_T^2=\langle T|H^2|T\rangle-E_T^2,
$$

and the computed overlap $\widetilde s=\langle T|\widetilde\phi\rangle$. Cauchy–Schwarz and the triangle inequality give

$$
|\langle T|(H-\widetilde E_L)|e\rangle|
\leq
\eta\sqrt{\sigma_T^2+|\widetilde E_L-E_T|^2},
$$

$$
|\langle T|\phi\rangle|\geq|\widetilde s|-\eta.
$$

Consequently, a bound using the computed local energy and overlap is

$$
\boxed{
|\widetilde E_L-E_L|
\leq
\frac{
\eta\sqrt{\sigma_T^2+|\widetilde E_L-E_T|^2}
}{
|\widetilde s|-\eta
},
\qquad |\widetilde s|>\eta.
}
$$

This is a certificate only when $\eta$ is a valid upper bound on the full walker’s state error. If $|\widetilde s|\leq\eta$, the certificate is inconclusive; the actual energy error need not be large.

**Discarded weight enters through its square root.** For one exact Schmidt truncation of a normalized state, with Schmidt weights $\lambda_a$,

$$
\delta_\chi=\sum_{a>\chi}\lambda_a.
$$

If the retained state is left unnormalized,

$$
\|\phi-\widetilde\phi\|^2=\delta_\chi,
\qquad \eta=\sqrt{\delta_\chi}.
$$

If it is renormalized instead, with the phase aligned,

$$
\eta^2=2\left(1-\sqrt{1-\delta_\chi}\right)
\simeq\delta_\chi.
$$

Thus the generic energy-error bound scales as $\sqrt{\delta}$ at fixed overlap and energy scale, not as $\delta$.

For a whole chain, a single cut’s discarded weight is insufficient. A standard MPS approximation theorem guarantees the existence of a bond-$\chi$ approximation satisfying

$$
\|\phi-\phi_\chi\|^2
\leq 2\sum_{b=1}^{L-1}\delta_b(\chi),
$$

where $\delta_b(\chi)$ is the exact state’s Schmidt tail at cut $b$ [1]. This existence result does not automatically certify the output of an arbitrary gate-truncation algorithm.

In the Gaussian-to-MPS implementation:

- A discarded weight measured on the reference walker used to choose fixed sector ranks does not certify subsequent walkers.
- A local tensor SVD’s discarded Frobenius norm equals a physical state-norm error only when the surrounding bases are orthonormal, as in a suitable canonical gauge.
- Repeated truncations require a global error estimate appropriate to the actual compression procedure.

**Why bond dimensions are insufficient.** The walker dimension $\chi_w$ specifies where the Schmidt spectrum is cut, but not its tail weight. The trial dimension $\chi_T$ specifies neither $\sigma_T$ nor the overlap with a particular walker. Near-zero overlaps can strongly amplify errors. Constrained-path positivity controls an overlap’s sign, not its distance from zero.

Conversely, if the trial is an exact eigenstate,

$$
H|T\rangle=E_T|T\rangle,
$$

then $E_L=\widetilde E_L=E_T$ for every walker with nonzero overlap. Walker truncation causes no local-energy error in this limit, provided the numerator and denominator use the same approximate walker and $H|T\rangle$ is represented exactly.

**Opposite error signs occur even at identical discarded weight.** Consider two sites, one fermion, and

$$
H=-t\left(|10\rangle\langle01|+|01\rangle\langle10|\right),
\qquad t>0.
$$

Take $|T\rangle=|10\rangle$ and the two Slater walkers

$$
|\phi_\pm\rangle=
\frac{|10\rangle\pm a|01\rangle}{\sqrt{1+a^2}},
\qquad 0<a<1.
$$

Both have positive trial overlap. Rank-one Schmidt truncation keeps the $|10\rangle$ component in both cases and discards the same weight,

$$
\delta=\frac{a^2}{1+a^2}.
$$

Yet

$$
E_{L,\pm}=\mp ta,\qquad
\widetilde E_{L,\pm}=0,\qquad
\Delta E_{L,\pm}=\pm ta.
$$

Therefore,

$$
|\Delta E_L|=t\sqrt{\frac{\delta}{1-\delta}}.
$$

This proves that the error can have either sign and that the $\sqrt{\delta}$ scaling can occur. The signs depend deterministically on the discarded components. AFQMC populations and weights need not sample them symmetrically, so truncation can produce systematic bias.

**Keep three effects separate in the pipeline.**

1. **Walker conversion:** the bound above compares the exact determinant with its truncated MPS against the same fixed trial. It does not bound the error relative to the ground-state energy or to a different, larger-bond trial.
2. **Compression of $H|T\rangle$:** if this introduces a state-norm error at most $\zeta$, its additional local-energy error is bounded by
   $$
   \frac{\zeta\,\|\widetilde\phi\|}
        {|\langle T|\widetilde\phi\rangle|}.
   $$
   The trial variance used in the certificate must also be computed accurately or replaced by a certified upper bound.
3. **Changed propagation:** approximate overlaps change field probabilities, constraints, and population weights. A bound for a fixed walker does not bound the resulting change in the sampled ensemble.

For diagnostics, record the global walker-error estimate $\eta$, the consistently scaled overlap $|\widetilde s|$, and $\widetilde E_L$; compute the trial quantities $E_T$ and $\sigma_T$ once. These provide a more meaningful accuracy assessment than bond dimension or a median discarded weight alone.

[1] F. Verstraete and J. I. Cirac, [*Matrix product states represent ground states faithfully*](https://arxiv.org/abs/cond-mat/0505140), Lemma 1. The local-energy ratio bound and the two-site example above follow directly from the displayed algebra.

