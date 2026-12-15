# From symmetric qubits to a loss–amplifier channel

## Statement and scope

Fix a noise point in either family in the [main table](../README.md), or more generally take $\alpha+\beta=1$, $\alpha>\beta>0$, $0<\gamma^2<\alpha$ and $0<\gamma\le\alpha$. The bound $\gamma\le\alpha$ ensures complete positivity: the unnormalized Choi eigenvalues $\alpha+\gamma,\alpha-\gamma,\beta,\beta$ are all nonnegative. Both families satisfy it: $\alpha-\gamma=(1-\gamma)^2/2$ for BB84 and $\alpha-\gamma=0$ for two-Pauli.

Fix a real array $a_{ik}$ of finite weight support $0\le k\le K$ and finite reference dimension $R$, not identically zero. Normalize by $T=\sum_{ik}a_{ik}^2$. For **each** $n\ge K$ put

$$
|\psi_n\rangle=T^{-1/2}\sum_{ik}a_{ik}|i\rangle_R|D^Y_{n,k}\rangle,
\qquad \rho_n=\operatorname{Tr}_R|\psi_n\rangle\langle\psi_n|.
$$

Here the Dicke vector is the normalized uniform sum of strings with $k$ minus signs in the Pauli-Y eigenbasis. Replace the Dicke vector by number state $|k\rangle$ to define $\rho_*$ by the same prescription. Set

$$
\gamma=1-2q,\quad \alpha=\begin{cases}(1+\gamma^2)/2&\text{BB84},\\\gamma&\text{two-Pauli},\end{cases}
\quad \beta=1-\alpha,\qquad \eta=\gamma^2/\alpha,\qquad H=(\alpha-\beta)/\alpha.
$$

**Theorem.** As $n$ grows without bound, the **total** coherent information $I_c(\rho_n,\mathcal N_q^{\otimes n})$ converges to $I_c(\rho_*,\mathcal A_{1/H}\circ\mathcal L_\eta)$, where the maps are quantum-limited attenuation then amplification. In particular, the two positive limiting enclosures in `limit/` imply positivity for all sufficiently large finite blocks **at those respective noise points**. This is not a limit of optimized thresholds. No bound on the first such block is asserted. Since $|I_c|\le\log_2 R$, the rate of this sequence tends to zero; any one positive finite block suffices to establish positive capacity.

## 1. Exact finite reduction

Put $w_{ik}=a_{ik}/\sqrt{\binom nk}$, extended by zero. In Y coordinates the single-use channel applied to the outer product of the column $(1,x)^t$ and row $(1,y)$ is

$$
A=\begin{pmatrix}\alpha+\beta z&\gamma y\\\gamma x&\beta+\alpha z\end{pmatrix},\quad z=xy.
$$

This follows by changing coordinates with rows $(1,-i)/\sqrt2,(1,i)/\sqrt2$ in the Pauli mixture. Extracting $x^k y^l$ in the tensor power generates both unnormalized Dicke sums. Schur–Weyl decomposition gives sectors $0\le s\le\lfloor n/2\rfloor$, $d=n-2s$, representation $\det(A)^s\operatorname{Sym}^d(A)$ and multiplicity $M_s=\binom ns-\binom n{s-1}$ (second term zero at $s=0$). The identity extends to singular matrices by polynomiality.

For output weights $r,c$, the degree difference fixes $k-l=r-c$, so set $x=1,y=z$. With $P_{drc}=[b^c](\alpha+\beta z+\gamma zb)^{d-r}(\gamma+(\beta+\alpha z)b)^r$, the joint block including multiplicity is

$$
B_s[ir,jc]=\frac{M_s}{T}\sqrt{\frac{\binom dr}{\binom dc}}
\sum_l w_{i,l+r-c}w_{j,l}[z^l]\det(A)^s P_{drc}.
$$

Take the reference partial trace for the marginal. Replacing repeated blocks by scaled blocks changes each entropy by the same log-multiplicity term because the two traces coincide sector by sector. The direct sums thus preserve the entropy **difference**, not each entropy separately. The comb condition $k=i\pmod 3$ splits the joint matrix by $r-i\pmod3$ and the marginal by $r\pmod3$.

`project.py` generates the lower triangle by multiplication by the second linear factor for positive rows and by the first for row zero. On the diagonal the missing neighbor satisfies $P_{d-1,r-1,r}=z(d-r)P_{d-1,r,r-1}/r$ by transposition, with zero contribution at $r=d$. Applying determinant powers to the input products by adjoint convolution uses coefficients $(\alpha\beta,\alpha^2+\beta^2-\gamma^2,\alpha\beta)$. Degrees above $K$ cannot feed lower coefficients; rows outside a leading principal section are not needed to generate that section. These are exact simplifications. Dropping physical output rows, by contrast, requires the penalty in §4.

## 2. Fixed-entry limit

Write $x=s/n$ (now a sector fraction), $u=1-2x$, $t=1/n$, $v=\beta/\alpha$, $D=(\alpha^2+\beta^2-\gamma^2)/(\alpha\beta)$. Divide $B_s$ by $p_s=\binom ns\beta^s\alpha^{n-s}$. After removing $(\alpha\beta)^s\alpha^d$, the multiplicity contributes $(u+t)/(1-x+t)$. The scalar $\log p_s$ terms again cancel. Thus coherent information is a binomial expectation of the entropy difference of these **unnormalized** matrices; set the integrand to zero above $n/2$. This holds also after a common output projection.

For $r\ge c$ choose $j$ factors of $\gamma zb$ from the first power in $P$, and $c-j$ factors of $(\beta+\alpha z)b$ from the second. Put $a=c-j$, $i=j+r-c$, $k=l-j$, with $0\le j\le\min(c,l)$ and impossible choices zero. Here $i,j$ denote photon indices, not reference labels. After substituting $z=tZ$, the input matrix element $(i+k,j+k)$ contributes to output $(i+a,j+a)$ with scalar

$$
\frac{u+t}{1-x+t}\sqrt{\frac{\binom dr}{\binom dc\binom n{i+k}\binom n{j+k}}}
\binom{d-r}{j}\binom r a (\gamma/\alpha)^{i+j}v^a t^{-k}
[Z^k](1+DtZ+t^2Z^2)^s(1+vtZ)^{d-r-j}(1+tZ/v)^a.
$$

The selected factors supply $z^j$, leaving $[z^{l-j}]f(z)=[z^k]f(z)=t^{-k}[Z^k]f(tZ)$. At fixed indices the last product converges coefficientwise to $\exp((xD+uv)Z)$. Using $\binom{m}{h}\sim m^h/h!$ for fixed $h$, the square root contributes the power $n^{(r-c-i-j-2k)/2}=n^{-j-k}$. The factors $\binom{d-r}{j}$ and $t^{-k}$ supply $n^j$ and $n^k$, respectively, leaving

$$
\frac{u}{1-x}\sqrt{\binom{i+k}k\binom{j+k}k\binom{i+a}a\binom{j+a}a}
(xD+uv)^k (u\gamma^2/\alpha^2)^{(i+j)/2}v^a.
$$

At $x=\beta$ the factors are $H,1-\eta,H\eta,1-H$, respectively. This is exactly the product of ket and bra amplitudes for losing $k$ then adding $a$ photons:

$$
L_k|m\rangle=\sqrt{\binom mk\eta^{m-k}(1-\eta)^k}|m-k\rangle,\qquad
G_a|m\rangle=\sqrt{\binom{m+a}a H^{m+1}(1-H)^a}|m+a\rangle.
$$

The loss term vanishes for $k>m$. The binomial and negative-binomial series give unit summed squared amplitudes, hence both maps preserve trace. `limit_proof.py` contracts these Kraus amplitudes directly. It does not fit a curve to finite data.

## 3. Passing to entropies

Fix an output cutoff $W$ and pad short blocks by zeros. The fixed-entry limits are uniform on a closed neighborhood of $\beta$ inside $(0,1/2)$. Elsewhere the scaled projected entries grow at most polynomially in $n$: expand only the finitely many coefficients needed above, bounding binomials by powers of $n$ and nonzero denominator binomials below by one. The same holds for their fixed-dimensional entropies since $|z\log z|\le 1+z^2$ for $z\ge0$. Exponentially small binomial tails therefore vanish. Concentration and continuity of $-z\log z$ at zero give convergence of projected entropy differences and traces.

To remove $W$, let $\delta$ be the discarded mass. Pinching into kept and discarded output spaces increases **each** entropy by a number in $[0,h(\delta)]$ in nats: pinching is a random unitary, and coherently copying the projection label to a qubit bounds the increase by its entropy. Their difference therefore changes by at most $h(\delta)$. By Araki–Lieb and subadditivity, the discarded unnormalized entropy difference has magnitude at most $\delta\log R$; scalar normalization terms cancel. This remains true with sector labels on the output. Thus the total error is at most

$$
h(\delta)+\delta\log R\le\delta(1-\log\delta+\log R).
$$

The limiting number distribution has a geometric tail times a fixed polynomial, so its entropy is finite and the deficit tends to zero. For each $W$ the finite deficits converge to the limiting deficit. Taking first the large-block limit and then increasing $W$ proves the theorem without assuming dimension-independent entropy continuity. No rate of convergence or uniqueness of an entropy zero is needed.

## 4. Interval error budget

The array entries are exact binary64 dyadics; noise strings are exact rationals. The computations use 224-bit Arb enclosures. A floating eigensolver proposes a basis only. After a polar Newton step the code checks $e=\|Q^tQ-I\|_F<0.01$. Singular values imply an orthogonal polar factor $U$ with $\|Q-U\|_F\le e$. For a PSD block $B$, the Frobenius distance from $U^tBU$ to the diagonal of $Q^tBQ$ is bounded by the off-diagonal Frobenius norm of $Q^tBQ$ plus $3e\operatorname{tr}B$. Call the bound $b$.

Hoffman–Wielandt and Cauchy–Schwarz bound total sorted spectral displacement by $L=\sqrt{m}b$ in dimension $m$. The trace and defect checks place both lists in $[0,2]$. For a displacement $z\le0.1$, the change of $-x\log x$ has magnitude at most $z(2-\log z)$ by concavity and the derivative lower bound $-2$. Jensen gives $L(2+\log(m/L))$ for the sum, interpreted as zero at zero. This is a direct Fannes–Audenaert-type continuity estimate for subnormalized spectra, not an application of a normalized-state formula to a truncated matrix. A diagonal interval meeting zero uses nonnegativity and the increasing branch below $1/4$.

The mass deficit is bounded by the interval upper bound on $|1-\operatorname{tr}(\text{kept})|$, checked below $0.01$. The limiting run uses §3. Full finite runs use a looser bound: the scaled direct sums have dimension at most $D_0=R(n+1)^2$, so each discarded entropy is at most $\delta\log(D_0/\delta)$. Including pinching and both entropies costs at most $2\delta(1+\log D_0-2\log\delta)$ nats. Both envelopes increase over the checked range. The code widens symmetrically, divides by $\log 2$, and tests the entire ball against zero. Printed progress rows lack the final penalty and are not certificates.
