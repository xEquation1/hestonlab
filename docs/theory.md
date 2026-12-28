# Defending hestonlab at a whiteboard

**Start with the question.** A constant-volatility model cannot generally match all strikes of an option chain. Can letting variance move explain the smile, and what risk remains after we hedge? The project separates the model, the numerical approximation and the evidence for the fitted parameters. Each can fail on its own.

**Suggested route.** Draw the two correlated shocks. Derive the pricing PDE, plug in an exponential to get the characteristic function, then explain how you checked prices without using that function. Finish by showing the BTC expiry holdout and the cost of frequent hedging.

[Model](#model) · [Black–Scholes](#black) · [Transform](#transform) · [Inversion](#inversion) · [Simulation](#simulation) · [PDE](#pde) · [Exercise](#exercise) · [Calibration](#calibration) · [Hedge](#hedge) · [Questions](#questions) · [Sources](#sources)

<a id="model"></a>
## 1. What is random?

Write $t$ for calendar time, $T$ for expiry and $\tau=T-t$ for time remaining. In Python, `Option.t` always means **time remaining in years**. The stock price is $S$, the strike is $K$, the continuously compounded cash rate is $r$ and the continuous dividend yield is $q$. The forward and discount factor are

$$
F=S e^{(r-q)\tau},\qquad B=e^{-r\tau}.
$$

For example, buying $e^{-q\tau}$ shares and reinvesting dividends leaves one share at expiry. Funding that purchase explains the forward. Under a pricing measure $Q$ we model

$$
\begin{aligned}
dS &= (r-q)S\,dt+S\sqrt v\,dW_S,\\
dv &= \kappa(\theta-v)\,dt+\xi\sqrt v\,dW_v,\\
dW_S\,dW_v &= \rho\,dt.
\end{aligned}
$$

Think of $dW$ as a shock of typical size $\sqrt{dt}$. A simulator can use independent normals $Z_v,Z_\perp$ and form $Z_S=\rho Z_v+\sqrt{1-\rho^2}Z_\perp$. Its variance is one and its covariance with $Z_v$ is $\rho$.

| Input in [core.py](../src/hestonlab/core.py) | Meaning | What to watch |
|---|---|---|
| `v0` | Variance now | A 20% starting volatility means 0.04 variance |
| `theta` | Long-run mean variance | Its square root need not equal mean volatility |
| `kappa` | Pull back towards the mean per year | The mean gap halves in $\log(2)/\kappa$ years |
| `xi` | Volatility of the variance process | Stronger random variance changes can produce heavier tails |
| `rho` | Correlation between the two shocks | Negative values couple a fall in spot to an upward variance shock |

$Q$ is chosen for pricing. Risk-neutral stock drift follows from financing and dividends. The stock and cash alone cannot generally hedge both shocks. Hence no-arbitrage alone does not fix the risk-neutral variance dynamics. We fit them to options. Using them as forecasts of future returns would require a separate argument.

### A useful expression to derive first

The stochastic integral has mean zero. Taking the conditional expectation of the variance equation gives the ordinary differential equation $m'=\kappa(\theta-m)$ starting at $v$. Solve it and integrate once.

$$
m(s)=\theta+(v-\theta)e^{-\kappa s},\qquad
I=E_t\!\left[\int_t^T v_s\,ds\right]
=\theta\tau+(v-\theta)\frac{1-e^{-\kappa\tau}}{\kappa}.
$$

When $\xi=0$ the entire variance path is deterministic, so $\sqrt{I/\tau}$ is the **exact** equivalent Black volatility. With random variance it is only a convenient baseline. A nonlinear payoff depends on the distribution of the path, including its correlation with spot.

The Feller condition $2\kappa\theta\ge\xi^2$ keeps a strictly positive initial CIR variance away from zero. When it fails, the continuous process can hit zero and remains nonnegative. Positive drift $\kappa\theta$ pushes it away again. That is different from a negative Euler update caused by discretization. [Tests](../tests/test_fourier.py) include an initial point at zero and parameters on both sides of the condition.

<a id="black"></a>
## 2. Black–Scholes and implied volatility

With constant $\sigma$, Itô's rule for the logarithm subtracts half the instantaneous variance from the drift. Thus $S_T=F\exp(-w^2/2+wZ)$, where $w=\sigma\sqrt{\tau}$ and $Z$ is standard normal. The call is worth the discounted expectation of $(S_T-K)^+$.

The call finishes in the money when $Z>-d_2$, with

$$
d_1=\frac{\log(F/K)}{w}+\frac w2,\qquad d_2=d_1-w.
$$

The strike part of the expectation gives $K\Phi(d_2)$. For the stock part, complete the square in the standard normal density $\varphi$. The identity $e^{wz-w^2/2}\varphi(z)=\varphi(z-w)$ shifts the threshold by $w$. With $A=S e^{-q\tau}$ and $D=KB$ this leaves

$$
C=A\Phi(d_1)-D\Phi(d_2),\quad
P=D\Phi(-d_2)-A\Phi(-d_1),\quad C-P=A-D.
$$

### Where the Greeks come from

Differentiate. Terms involving derivatives of the two normal arguments simplify because $A\varphi(d_1)=D\varphi(d_2)$. For example, $d_1$ and $d_2$ have identical spot derivatives, so those terms cancel in delta. Differentiating that delta gives gamma. Put $s=+1$ for a call or $-1$ for a put and $N_i=s\Phi(sd_i)$.

$$
\begin{aligned}
\Delta&=e^{-q\tau}N_1,&
\Gamma&=\frac{e^{-q\tau}\varphi(d_1)}{S w},\\
\mathrm{Vega}&=A\varphi(d_1)\sqrt{\tau},&
\mathrm{Rho}_{\rm rate}&=\tau D N_2,\\
\Theta_{\rm calendar}&=-\frac{A\varphi(d_1)\sigma}{2\sqrt{\tau}}
+qA N_1-rD N_2.
\end{aligned}
$$

Calendar theta is $-\partial V/\partial\tau$. Rate rho differs from shock correlation. Divide vega and rate rho by 100 for a one percentage-point bump. [The tests](../tests/test_black.py) perturb the inputs and compare slopes with the analytical formulas. The API declines to give a single Greek convention at expiry or zero volatility.

### Why solve for total standard deviation?

For $\tau>0$, positive vega makes the price strictly increasing in volatility. The lower bound is $\max(s(A-D),0)$ and the upper limit is $A$ for calls or $D$ for puts. The lower bound corresponds to zero volatility. The upper limit needs infinite volatility. At expiry all volatilities give the same payoff.

[black.py](../src/hestonlab/black.py) works in $w$. It doubles the upper bracket until the target is enclosed, then uses Brent's method. Bisection keeps the root bracketed when interpolation is unreliable. Three details matter.

- Use parity to isolate the small out-of-the-money premium. Subtract tiny normal tails using their logarithms and `expm1`. For $x\ge y$, $e^x-e^y=-e^x\operatorname{expm1}(y-x)$.
- Near the upper bound, solve for the remaining premium gap using normal tails directly.
- A rounded price cannot reveal time value that was already lost. Locally $\delta\sigma\approx\delta V/\mathrm{Vega}$. Tiny vega makes IV intrinsically sensitive to ticks.

<a id="transform"></a>
## 3. From two shocks to the Little Heston Trap

Remove the known drift by defining $X_s=\log(S_{t+s}/S_t)-(r-q)s$. We need $\phi(u)=E_t[e^{iuX_\tau}]$. In particular $X_\tau=\log(S_T/F)$. This convention explains the absence of spot, rates and strike in `characteristic`.

Itô's rule gives $dX=-v\,dt/2+\sqrt v\,dW_S$. For a smooth function of $(x,v)$ the generator is

$$
L=-\tfrac12v\partial_x+\kappa(\theta-v)\partial_v
+\tfrac12v\partial_{xx}+\rho\xi v\partial_{xv}
+\tfrac12\xi^2 v\partial_{vv}.
$$

The mixed factor has no half because the symmetric cross terms occur twice. To propagate the terminal function $e^{iux}$ for time $\tau$, solve $f_\tau=Lf$. Try $f=\exp(iux+C(\tau)+D(\tau)v)$. Here $C,D$ denote transform coefficients. Every derivative is the same exponential times a simple factor. Cancel it and equate the constant and variance coefficients.

$$
C'=\kappa\theta D,\qquad
D'=\tfrac12\xi^2D^2+(\rho\xi i u-\kappa)D-\tfrac12(u^2+iu),
\qquad C(0)=D(0)=0.
$$

This is the affine trick. A two-state PDE has become two scalar ordinary differential equations for each frequency. With $z=u^2+iu$, $b=\kappa-\rho\xi iu$ and $d=\sqrt{b^2+\xi^2z}$, the roots of the Riccati polynomial are $r_\pm=(b\pm d)/\xi^2$. Separate variables to get

$$
\frac{D-r_-}{D-r_+}=g e^{-d\tau},\qquad
g=\frac{b-d}{b+d}.
$$

Solve for $D$ and integrate $C'$. Choose the square root with nonnegative real part.

$$
\begin{aligned}
D &= \frac{b-d}{\xi^2}\frac{1-e^{-d\tau}}{1-g e^{-d\tau}},\\
C &= \frac{\kappa\theta}{\xi^2}
\left[(b-d)\tau-2\log\frac{1-g e^{-d\tau}}{1-g}\right],\\
\phi(u)&=\exp(C+Dv_0).
\end{aligned}
$$

The Little Trap form uses the decaying exponential. Algebraically equivalent versions using a growing exponential can overflow or cross the complex logarithm's branch cut. A jump in that logarithm can corrupt an otherwise smooth integral.

[The code](../src/hestonlab/fourier.py) computes $m=b-d=-\xi^2z/(b+d)$ to avoid cancellation, $h=(1-e^{-d\tau})/(2d)$ via `expm1`, then $D=-zh/(1+mh)$. The log argument simplifies to $1+mh$. Its real log magnitude is $\tfrac12\log(1+2\Re(mh)+|mh|^2)$. The phase comes from the complex argument. We use the identically zero Riccati solution at $u=0,-i$ and the deterministic Gaussian transform for $\xi=0$. The intended contours are the real axis and $u-i/2$. Arbitrary complex moments need their own domain checks.

**Three quick diagnostics.** $\phi(0)=1$ checks total probability. $\phi(-i)=1$ expresses the forward normalization. $\phi(-u)=\overline{\phi(u)}$ for real $u$. The first two points are handled explicitly in code. The [independent transform test](../tests/test_fourier.py) integrates the Riccati system numerically at other complex arguments.

<a id="inversion"></a>
## 4. Two ways to extract the price

### A. Lewis quadrature

The call payoff is $S_T-\min(S_T,K)$. To see the half-unit shift, set $x=\log(F/K)$ and write

$$
\min(S_T,K)=\sqrt{FK}\ e^{X_\tau/2}e^{-|x+X_\tau|/2}.
$$

The Fourier transform of $e^{-|y|/2}$ is $1/(u^2+1/4)$. Integrate separately on either side of zero to check. Inverting it, taking expectations and exploiting conjugate symmetry gives

$$
C=B F-\frac{B\sqrt{FK}}{\pi}\int_0^\infty
\frac{\Re[e^{iux}\phi(u-i/2)]}{u^2+1/4}\,du.
$$

The factor $e^{X_\tau/2}$ caused the imaginary shift. Subtract the same formula for the Gaussian reference with integrated variance $I$. Its shifted transform is $e^{-I(u^2+1/4)/2}$. Only the difference is integrated, then the known Black price is restored. The same correction works for puts by parity. The change of variable $y=u\sqrt I$ keeps a narrow return distribution from spreading the integrand too far. Adaptive quadrature reports integration problems as errors.

### B. COS

Approximate the density of $X_\tau$ by a cosine series on $[a,b]$. Set $u_j=j\pi/(b-a)$. The density coefficient is approximately $2\Re[\phi(u_j)e^{-iu_j a}]/(b-a)$ because we replace a truncated expectation by one over the whole line. The zero-frequency term has half weight.

For $k=K/F$ a put per unit forward has payoff $(k-e^x)^+$. Integrate only to $c=\operatorname{clip}(\log k,a,b)$. The cosine payoff integral is $k\Psi_j-\chi_j$, with $\alpha_j=u_j(c-a)$ and

$$
\Psi_j=\frac{\sin\alpha_j}{u_j}\ (j>0),\quad \Psi_0=c-a,\qquad
\chi_j=\frac{e^c(\cos\alpha_j+u_j\sin\alpha_j)-e^a}{1+u_j^2}.
$$

Here $\chi$ denotes the integral of $e^x$ times the cosine. Sum density coefficients times payoff integrals and multiply by $BF$. The put payoff is bounded, so calls are recovered by parity. One frequency vector prices an entire expiry. This makes COS convenient inside an optimizer.

The interval in `cos_puts` is centered at $-I/2$. Its radius is $L[\sqrt I(1+h/2)+0.3h]$ where $h=\xi(1-e^{-\kappa\tau})/\kappa$. This is a **heuristic** for widening the domain under large persistent shocks. Increasing $L$ reduces tail truncation but also lowers the largest frequency at fixed term count. Increase both and examine stability. Fourier methods share the same transform. A PDE, a simulation and an external oracle help detect errors they share.

```python
from hestonlab import Heston, Option, cos_price, quad_price

p = Heston(0.05, 0.8, 0.04, 0.8, -0.8)
c = Option(100, 100, 1, 0.03, 0.01)
ref = quad_price(c, p)
for terms, width in [(256, 14), (1024, 14), (4096, 18)]:
    print(terms, width, cos_price(c, p, terms=terms, width=width) - ref)
assert abs(cos_price(c, p, terms=4096, width=18) - ref) < 2e-6
```

<a id="simulation"></a>
## 5. Simulating joint paths

The European Monte Carlo estimator averages $B\,g(S_T)$ for payoff $g$. Its usefulness extends to payoffs depending on the whole path. The hard part here is keeping spot and variance consistent when variance gets close to zero. See [monte_carlo.py](../src/hestonlab/monte_carlo.py).

### Full truncation Euler

For step length $h$ store an auxiliary value $\tilde v$ and take $v^+=\max(\tilde v,0)$. With the two normals from Section 1,

$$
\begin{aligned}
\tilde v'&=\tilde v+\kappa(\theta-v^+)h+\xi\sqrt{v^+h}\,Z_v,\\
\log(S'/S)&=(r-q-v^+/2)h+\sqrt{v^+h}\,Z_S.
\end{aligned}
$$

Both variance coefficients use the positive part. The leading $\tilde v$ is retained even when negative. Replacing it by zero as well would change the scheme and its bias. The log update keeps spot positive. Given the current state, the Gaussian exponential has mean one after subtracting half its variance.

### Andersen quadratic-exponential (QE)

Use the exact first two **conditional moments** of CIR variance. Set $e=\exp(-\kappa h)$ and $m=\theta+(v-\theta)e$. Itô's rule applied to $v^2$ gives

$$
\frac{d}{dh}E[v_h^2]=(2\kappa\theta+\xi^2)E[v_h]-2\kappa E[v_h^2].
$$

Substitute the mean, solve this linear equation and subtract $m^2$.

$$
s^2=\frac{\xi^2(1-e)}{\kappa}
\left[ve+\frac{\theta}{2}(1-e)\right],\qquad
\psi=\frac{s^2}{m^2}.
$$

Choose a nonnegative distribution matching these moments. The choice changes at $\psi=1.5$, inside the region where both distributions work.

**Small dispersion.** Let $v'=a(b+Z_v)^2$. The mean is $a(1+b^2)$ and the variance is $2a^2(1+2b^2)$. Equating them gives

$$
b^2=2/\psi-1+\sqrt{(2/\psi)(2/\psi-1)},\qquad a=m/(1+b^2).
$$

**Large dispersion.** Draw a point mass at zero with probability $p$ and an exponential of rate $\beta$ otherwise. Matching $(1-p)/\beta=m$ and $2(1-p)/\beta^2=m^2+s^2$ gives

$$
p=(\psi-1)/(\psi+1),\qquad \beta=(1-p)/m.
$$

For $U=\Phi(Z_v)$ use zero when $U\le p$ and $\log[(1-p)/(1-U)]/\beta$ otherwise. The atom near zero is a numerical approximation. Both branches match two moments, which does not imply an exact transition law.

### Why the M in QE-M?

An approximate variance step can distort the mean of the stock. Decompose $dW_S$ into its variance-driven and independent pieces. Integrate the variance equation to replace $\int\sqrt v\,dW_v$ by $(v'-v-\kappa\theta h+\kappa\int v\,dt)/\xi$. Approximate the integrated variance over the step by $h(v+v')/2$. After collecting terms, the random part of the log return is

$$
K_2v'+\sqrt{K_3(v+v')}\,Z_\perp,\qquad
K_2=\frac{\rho}{\xi}(1+\kappa h/2)-h/4,\quad
K_3=(1-\rho^2)h/2.
$$

Conditional on the old $v$, the remaining terms are deterministic. Choose that constant to enforce $E[S'/S\mid v]=e^{(r-q)h}$. Integrate out $Z_\perp$ using the normal moment-generating function. Write $A=K_2+K_3/2$ and $M(A)=E[\exp(Av')\mid v]$. The corrected update is

$$
\log(S'/S)=(r-q)h+K_2v'-\log M(A)-K_3 v/2+\sqrt{K_3(v+v')}Z_\perp .
$$

One line of conditional expectation verifies it. The quadratic branch has $\log M=-\tfrac12\log(1-2Aa)+Aab^2/(1-2Aa)$. The mixture branch gives $M=p+(1-p)\beta/(\beta-A)$. The denominators must be positive. The code asks for smaller steps if this moment diverges. At $\xi=0$ it uses exact deterministic integrated variance.

### Measuring uncertainty

The stock control replaces payoff $Y$ by $Y-\beta(S_T-F)$. Since $E[S_T]=F$, its expectation is unchanged. Minimizing the variance of this expression gives $\beta^*=\operatorname{Cov}(Y,S_T)/\operatorname{Var}(S_T)$. We use a fixed proxy, the Black delta at $\sqrt{I/\tau}$. It avoids fitting a coefficient on the same paths. Its effectiveness depends on payoff and model.

Antithetics run $Z$ and $-Z$ together. Average a pair **before** computing sample variance. For $n$ independent pair averages with sample standard deviation $s$, the standard error is $s/\sqrt n$. A normal 95% interval is approximately the estimate plus or minus 1.96 standard errors, assuming finite variance and adequate sampling. A control and antithetics can interact. Neither guarantees a smaller error on every contract.

A path-count experiment measures sampling variability. A step-count experiment against quadrature looks at bias plus sampling noise. To halve a Monte Carlo standard error one typically needs four times the independent samples. Extra paths cannot remove a biased time step. See [the experiment](../scripts/convergence.py) and [conditional moment tests](../tests/test_mc.py).

```python
from hestonlab import Heston, Option
from hestonlab.monte_carlo import mc_price

c = Option(100, 100, 1)
p = Heston(0.04, 1.8, 0.04, 0.55, -0.65)
for paired in (False, True):
    for control in (False, True):
        e = mc_price(c, p, paths=8000, steps=32, seed=13, antithetic=paired, control=control)
        print(paired, control, e.price, e.stderr)
        assert e.samples == (4000 if paired else 8000)
```

<a id="pde"></a>
## 6. An independent route through the PDE

Let $V(S,v,\tau)$ be today's European value with $\tau$ years left. Over a small interval, discounting the conditional expected future value must recover today's value. Expand with Itô's rule. The $dS\,dv$ term is $\rho\xi Sv\,dt$. Set the expected discounted drift to zero and use $\partial_t=-\partial_\tau$.

$$
V_\tau=\tfrac12 vS^2 V_{SS}+\rho\xi SvV_{Sv}
+\tfrac12\xi^2vV_{vv}+(r-q)SV_S+\kappa(\theta-v)V_v-rV.
$$

At $\tau=0$ the surface is the payoff. We march **away from expiry**, so the final computed slice is today. In [pde.py](../src/hestonlab/pde.py) each row has fixed variance. Flattening rows lets a Kronecker product apply one-dimensional derivative matrices across the whole grid.

### Space and boundaries

Place a grid node exactly at the strike. Hyperbolic-sine spacing clusters spot points near the kink, especially for short maturities, and variance points near zero. Fit a quadratic through neighboring values on each line. For left and right distances $\ell,h$ the centered first derivative weights are

$$
\left(-\frac{h}{\ell(\ell+h)},\frac{h-\ell}{\ell h},
\frac{\ell}{h(\ell+h)}\right).
$$

These weights differentiate a constant, a line and a quadratic exactly. The same interpolation gives the second derivative. At the variance endpoints the drift uses three one-sided points.

| Boundary | Numerical choice and reason |
|---|---|
| $S=0$ | The stock stays there. A European put pays $K$ at expiry, the call pays zero |
| Large $S$ | Use the discounted forward intrinsic asymptote. Far enough out, a call is nearly a forward |
| $v=0$ | Keep the limiting equation with $\kappa\theta V_v$. All second derivative coefficients vanish |
| Large $v$ | Assume $V_{vv}=0$ and retain drift and the one-sided mixed derivative. This is an approximation |
| American spot edges | Also compare the European asymptote with exercise now |

Moving a boundary farther away and increasing node counts answer different questions. At fixed node count a larger domain can reduce local resolution. Centered stencils can also oscillate in drift-dominated regions. A small negative price on a coarse grid is a warning to check convergence. We avoid hiding it behind a broad price clamp.

### Why alternating directions?

Write $U'=(A_0+A_1+A_2)U$ after discretizing space. $A_0$ is the mixed term, $A_1$ contains spot derivatives, and $A_2$ contains variance derivatives. Each directional part carries half the discount. A fully implicit step would couple the entire grid. Craig–Sneyd instead solves along each direction and corrects for the mixed term.

For a full step $h$ and weight $\omega=1/2$, start with $Y_0=U+h(A_0+A_1+A_2)U$ and impose the new spot boundaries. Define a sweep by solving twice, for $j=1,2$,

$$
(I-\omega h A_j)Y_j=Y_{j-1}-\omega h A_j U.
$$

Correct the predictor to $\widehat Y_0=Y_0+\tfrac h2 A_0(Y_2-U)$ and sweep again with the same old $U$. The result is the new surface. Constant matrices allow sparse LU factors to be reused. The payoff kink contains high-frequency components. Two initial Douglas half steps with weight one damp them, skip the mixed correction and reuse the same factors because $1\times h/2=(1/2)\times h$.

Use bilinear interpolation for off-grid prices. A second-order formula for smooth solutions does not promise second-order accuracy across a kink, poorly placed boundary or free exercise boundary. [The grid tests](../tests/test_pde.py) directly compare refined and coarse prices with quadrature.

```python
from hestonlab import Heston, Option, quad_price
from hestonlab.pde import Grid, pde_price

c = Option(100, 100, 1, 0.05)
p = Heston(0.05, 0.8, 0.04, 0.8, -0.8)
errors = [
    abs(pde_price(c, p, g) - quad_price(c, p)) for g in (Grid(80, 32, 50), Grid(160, 64, 100))
]
print(errors)
assert errors[1] < errors[0]
```

<a id="exercise"></a>
## 7. Exercise as an optimal stopping decision

At any allowed date, choose between immediate payoff $g$ and expected discounted continuation. The word **expected** matters. Choosing the best exercise date after seeing the entire path gives the investor impossible foresight.

### PDE obstacle

For continuous exercise the payoff forms a floor. Write $A$ for the spatial pricing operator including discounting.

$$
U\ge g,\qquad U_\tau-AU=\lambda\ge0,\qquad (U-g)\lambda=0.
$$

Above the floor we solve the usual PDE. On the floor the nonnegative multiplier prevents the value from falling through it. Ikonen–Toivanen splitting adds $h\lambda_{\rm old}$ to the predictor, performs the ADI solve to get $\bar U$, then makes a pointwise correction

$$
Z=\bar U-h\lambda_{\rm old},\quad U_{\rm new}=\max(Z,g),\quad
\lambda_{\rm new}=(U_{\rm new}-Z)/h.
$$

In each cell either the multiplier is zero or the value equals the payoff. This solves the local constraint exactly, while splitting and gridding still introduce approximation error.

### Longstaff–Schwartz

[american.py](../src/hestonlab/american.py) approximates the continuation conditional expectation on a finite exercise grid, so its policy is Bermudan.

1. Simulate training paths and initialize each future cash flow to the expiry payoff.
2. Move backward, discounting those cash flows by one step. On in-the-money paths, regress the discounted cash flow under the later policy on today's state.
3. With $x=S/K-1$ and $y=(v-\theta)/\max(v_0,\theta)$ use $1,x,x^2,x^3,y,y^2,xy,x^2y$. Scale inputs and use least squares directly. Forming normal equations would square the condition number. Skip dates with fewer than 32 eligible samples. This threshold is a practical heuristic.
4. Exercise on a training path when the immediate payoff covers fitted continuation. Replace its future value by today's payoff. Otherwise retain the **realized discounted** future cash flow for the next regression.
5. Time zero is a single state. Decide immediate exercise from training data. Freeze every decision rule and walk forward on independent test paths, stopping each once.

The expected value of an admissible policy is a lower bound on the optimum under the same dynamics. A finite Monte Carlo estimate need not be below the PDE. The two calculations also use different time grids and approximate dynamics. The reported SE conditions on a single fitted policy. Rerun the training stage with several seeds to measure policy instability.

The [tests](../tests/test_american.py) include an obvious immediate exercise case, puts with continuation value, a dividend-paying call and a non-dividend call. With $q=0$ and $r\ge0$, the European call lower bound $S-Ke^{-r\tau}$ already dominates positive immediate exercise. The right to exercise early should add no value in that special case.

<a id="calibration"></a>
## 8. From prices to a fitted surface

Calibration runs the model backwards. A quote is a triple $(\tau_i,x_i,\sigma_i)$ with $x_i=\log(K_i/F_i)$ and a decimal Black implied volatility. Under deterministic carry, dividing the option by $B_iF_i$ eliminates currency scale. For a put the normalized payoff is $(e^{x_i}-e^{X_i})^+$. The Black and Heston inversions must use the **same forward**.

For parameters $p=(v_0,\kappa,\theta,\xi,\rho)$, define residuals and the optimization problem

$$
e_i(p)=\sigma_{\rm model}(\tau_i,x_i;p)-\sigma_i,
\qquad \hat p=\arg\min_p \tfrac12\sum_i e_i(p)^2,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i e_i^2}.
$$

One volatility point means 0.01 decimal IV. A difference from 60% to 61% is one point. RMSE gives no direction, so plot signed errors too. Equal IV weights give each retained quote the same influence on the objective per unit of squared error. By $\delta V\approx\mathrm{Vega}\,\delta\sigma$, this upweights low-vega price differences compared with equal price weights. A densely quoted expiry can dominate. Bid–ask weights, robust losses and equalizing expiries are defensible alternatives if the objective changes.

### Algorithm

[calibration.py](../src/hestonlab/calibration.py) groups strikes by expiry, uses one COS transform per group, and runs vectorized bisection in total standard deviation on $[0,20]$ for 48 iterations. This fast inversion is intended for moderate moneyness. It checks Black bounds to a numerical tolerance. Use the scalar solver for extreme tails. The optimiser is SciPy's bounded trust-region least squares with finite-difference sensitivities and Jacobian-based step scaling.

| Parameter | Lower | Upper |
|---|---:|---:|
| $v_0$ | 0.0025 | 2.25 |
| $\kappa$ | 0.08 | 15 |
| $\theta$ | 0.0025 | 2.25 |
| $\xi$ | 0.03 | 5 |
| $\rho$ | −0.95 | 0.95 |

These are search choices. Feller is monitored separately. Tightening bounds can make a result appear stable by preventing the optimizer from exploring alternatives. A solution close to a bound deserves investigation even if the optimizer's active-set flag is empty.

### Synthetic recovery, then BTC

The [experiment](../scripts/calibrate.py) first constructs a synthetic surface via adaptive quadrature, scalar IV inversion and a seeded Gaussian perturbation **in IV space**. The optimizer sees only the perturbed quotes. Different numerical inversions reduce the risk of testing an algorithm against itself. They still share a characteristic function.

Next, [deribit.py](../src/hestonlab/deribit.py) reads the saved production API response. The server timestamp is in microseconds. Expiry is at 08:00 UTC and the fractional year uses actual elapsed seconds over 365 days. The exchange provides forward-based mark IV as a percentage. Use `underlying_price` for each forward and divide `mark_iv` by 100. The inverse premium is coin-denominated. Treating it as a dollar call price would give the wrong IV.

The [data notes](../data/README.md) specify filters and the checksum. They exclude short maturities, isolated expiries, extreme wings and contracts lacking valid two-sided markets or open interest. Calls above the forward and puts below it limit duplication. The exchange marks are already processed estimates. No complete static-arbitrage cleaning or executable quote model is included.

### Why the parameters can move even with small errors

Differentiate the residual vector locally. $e(p+\delta p)\approx e(p)+J\delta p$. If two columns of $J$ nearly cancel in a linear combination, parameters can move along that direction with little price change. The recorded condition number is the largest divided by smallest singular value of $J\,\operatorname{diag}(v_0,\kappa,\theta,\xi,1)$. Scaling compares relative changes in positive parameters and absolute changes in correlation. This is a local sensitivity diagnostic. It cannot certify a global fit or supply confidence intervals.

The mean variance formula gives intuition. At short tenors

$$
I/\tau=v_0+\tfrac12\kappa(\theta-v_0)\tau+O(\tau^2).
$$

The slope constrains a product. For long expiries, $I/\tau$ approaches $\theta$. Sparse coverage between the two can leave $\kappa$ weakly identified. Also, correlation and volatility of variance can partly trade off through the leverage term $\rho\xi$. A smile contains more information than mean variance, but these dependencies explain why a local least-squares minimum is only part of the answer.

In the [recorded calibration](../reports/calibration.json), compare the different starts with removing the shortest retained expiry. The starting values converge to very similar answers while the reduced data moves the optimum substantially. The latter fit is also used to predict the omitted marks. Comparing in-sample errors on different subsets alone would be misleading. A new date is needed for a time holdout.

```python
from pathlib import Path
from hestonlab import Heston
from hestonlab.calibration import Surface
from hestonlab.deribit import read_book

asof, quotes = read_book(Path("data/deribit_btc.json"))
market = Surface(quotes)
fit = market.fit(Heston(0.35, 2, 0.3, 1, -0.4))
print(asof, fit.params, 100 * fit.rmse, fit.condition, fit.active)
assert fit.success and fit.rmse < 0.006
```

<a id="hedge"></a>
## 9. Delta hedging and cash accounting

Imagine selling one option and holding $\delta$ shares. Over an infinitesimal interval the random part of the option change is $V_S\,dS+V_v\,dv$. Cash funding has no instantaneous variance. For $v>0$, choose $\delta$ to minimize the conditional variance of $dV-\delta\,dS$.

$$
\operatorname{Var}(dV)-2\delta\operatorname{Cov}(dV,dS)+\delta^2\operatorname{Var}(dS).
$$

Differentiate with respect to $\delta$ and set the result to zero. Since $\operatorname{Var}(dS)=S^2v\,dt$ and $\operatorname{Cov}(dv,dS)=\rho\xi Sv\,dt$,

$$
\boxed{\delta^*=\frac{\operatorname{Cov}(dV,dS)}{\operatorname{Var}(dS)}
=V_S+\frac{\rho\xi}{S}V_v}.
$$

This is a projection onto the risk that stock can span. $V_v$ means sensitivity to **variance**. A Black vega is a derivative with respect to volatility and cannot be substituted. The residual instantaneous variance is $(1-\rho^2)\xi^2vV_v^2\,dt$. At $v=0$ both instantaneous variances vanish, so local minimization no longer selects a unique hedge. We use the continuous limiting formula.

[hedging.py](../src/hestonlab/hedging.py) differentiates European PDE surfaces on the nonuniform grid and interpolates both slopes. A slice at remaining time $\tau$ is paired with the simulated state at elapsed time $T-\tau$. The stock-only benchmark uses a Black delta with the **initial option IV held constant**. Both approaches receive the same premium. The Heston strategy also knows current variance and the model parameters. This informational advantage matters.

### Trace one trade

Let $B_i=e^{-rt_i}$ and hold $d_i$ shares at the start of interval $i$. With dividend reinvestment there are $d_i e^{qh}$ shares at the end. The present value of the stock gain over this interval, including financing, is $d_i(B_{i+1}e^{qh}S_{i+1}-B_iS_i)$. At the next rebalance trade only the difference between target and carried shares.

For $N$ equal holding periods the discounted notional traded, including both endpoints, is

$$
L=S_0|d_0|+\sum_{i=1}^{N-1}B_i S_i |d_i-d_{i-1}e^{qh}|
+B_N S_N |d_{N-1}e^{qh}|.
$$

If one-way proportional cost is $c$ basis points, discounted terminal profit on a short option is

$$
\Pi=V_0+\sum_{i=0}^{N-1}d_i(B_{i+1}e^{qh}S_{i+1}-B_iS_i)
-B_Ng(S_N)-10^{-4}cL.
$$

This is a self-financing ledger written in present values. A one-interval calculation and independent finite differences of the Fourier price [check the implementation](../tests/test_hedging.py). The instantaneous hedge solves a frictionless local problem. Trading costs, latent variance, jumps, imperfect funding, discrete rebalancing and parameter uncertainty all change the practical choice. A lower P&L standard deviation can accompany a worse mean. Look at both.

<a id="questions"></a>
## 10. Interview practice

Try answering each in a sentence before reading the explanation. Then point to one file or experiment that supports it.

### Pricing and numerics

**1. Why bother with Heston when I can quote every contract in Black IV?**

An IV quotes one observed price. Heston links different contracts to a joint evolution of spot and variance. It can price unquoted strikes and generate hedge scenarios, at the cost of model risk.

**2. Does the Feller condition authorize discarding a calibration?**

It answers a boundary question. A violation allows variance to reach zero. It does not automatically invalidate the continuous model. I would check the boundary treatment, discretization bias and sensitivity to enforcing the constraint.

**3. If variance has a known mean, why not put that mean in Black–Scholes?**

In general the expected nonlinear payoff depends on more than expected integrated variance. With deterministic variance the substitution is exact. That limit is a useful unit test.

**4. Why is the Fourier transform exponential-affine?**

The generator coefficients are affine in variance after taking logs. With an exponential ansatz the derivative ratios are constants or linear in variance. Matching coefficients closes the system with two ODEs.

**5. What exactly does the Little Trap fix?**

It changes the algebra of the Riccati solution so the exponential decays and the log ratio behaves well on pricing contours. I also rationalize $b-d$ and compute small exponential differences with `expm1`. A numerical ODE solve tests the result separately.

**6. If COS and quadrature agree to ten digits, are you done?**

They can share a transform bug. I also compare with a grid solver, path simulation, a deterministic limit and a QuantLib benchmark. Absolute accuracy and relative accuracy differ greatly for low prices.

**7. How could a tiny price error produce a huge IV error?**

Vega can be close to zero in the wings or near expiry. Inverting the slope amplifies price errors. A price rounded to the lower bound has already lost its time value.

**8. How would you speed up a surface fit?**

Reuse transform coefficients across strikes at the same expiry and vectorize Black inversions. Profile before changing the optimizer. If transforms dominate, investigate analytic or automatic derivatives and verify them against finite differences.

### Simulation and exercise

**9. Why not take the absolute value of a negative Euler variance?**

Reflection adds positive variance immediately. Full truncation carries the latent value, evaluates coefficients at its positive part and lets the drift move it back. Each discretization needs a bias check.

**10. Why does QE use a mixture?**

The scaled squared normal cannot match arbitrarily large variance-to-mean-squared ratios. An atom at zero plus an exponential can. Both branches match the same conditional moments in their overlap.

**11. Why can more paths give a confidently wrong answer?**

The SE measures variability around the discrete-time estimator. A coarse variance scheme can shift its mean. Increasing paths then narrows the interval around that shifted mean. Show the two convergence panels.

**12. What would a broken martingale correction damage besides pricing?**

The stock control relies on a known terminal mean. If the scheme shifts it, subtracting the control introduces bias. Risk-neutral hedge P&L before costs could also acquire artificial drift.

**13. Why split the PDE?**

The directional solves reuse sparse factors and avoid solving a fully coupled system at every date. The correlation derivative couples spot and variance, so I keep it explicit and perform the Craig–Sneyd correction.

**14. What happens to the PDE at zero variance?**

The second-order terms vanish. Variance drift $\kappa\theta V_v$, stock drift and discounting remain. Imposing a zero option value there would discard future variance recovery.

**15. Why does using the best future payoff overstate an American option?**

It lets the holder see the future. Exercise must depend on information available now. Regression estimates continuation from the current state, and an independent path set measures the value of the frozen decisions.

**16. Why might your policy price exceed the PDE?**

Sampling error and the two numerical discretizations can reverse their measured order. Compare standard errors and grid refinements. For a persistent gap, check discounting, path leakage and the PDE boundary.

### Data and risk

**17. What is the strongest evidence that your calibration is unstable?**

Show the expiry omission experiment. Similar optima across initial guesses establish repeatability for those data. A substantial shift after removing one maturity demonstrates dependence on data coverage.

**18. Why use BTC forward moneyness?**

Deribit quotes IV relative to expiry forwards. Using the index for every expiry confuses carry with skew. Normalizing by the forward also removes the large BTC dollar scale.

**19. Why not minimize squared dollar errors?**

That is a different objective and may prioritize high-vega contracts. IV errors make smile mismatches interpretable. For execution I would inspect bid–ask uncertainty, stale quotes and dollar risk as well.

**20. Is Heston delta just a spot bump?**

A spot bump holding variance fixed gives $V_S$. A stock move also predicts part of the variance shock when $\rho\ne0$. Projecting that correlated part onto stock gives the extra $\rho\xi V_v/S$ term.

**21. Does the minimum-variance hedge always beat Black–Scholes after fees?**

No. It minimizes instantaneous variance in a specified continuous model. It does not minimize trading costs or guarantee lower realized risk. The simulation assumes observed variance and holds one IV fixed for the benchmark.

**22. Which limitation would you investigate next?**

For the calibration, repeat the expiry holdout over multiple dated chains and weight residuals by quote uncertainty. For hedging, estimate variance using only past observations and compare both strategies on new paths. Specify the metric and data split before looking at results.

<a id="sources"></a>
## Reading list and code map

- [Black and Scholes, The Pricing of Options and Corporate Liabilities](https://doi.org/10.1086/260062) and [Heston, A Closed-Form Solution for Options with Stochastic Volatility](https://doi.org/10.1093/rfs/6.2.327) underpin the pricing models.
- [Albrecher et al., The Little Heston Trap](https://www.ma.imperial.ac.uk/~ajacquie/IC_Num_Methods/IC_Num_Methods_Docs/Literature/HestonTrap.pdf), [Lewis on Fourier pricing](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=282110) and [Fang and Oosterlee on COS](https://doi.org/10.1137/080718061) explain the transform methods.
- [Lord, Koekkoek and van Dijk on biased schemes](https://doi.org/10.1080/14697680802392496) and [Andersen on efficient Heston simulation](https://www.risk.net/journal-of-computational-finance/2160370/simple-and-efficient-simulation-of-the-heston-stochastic-volatility-model) motivate the path generators.
- [Haentjens and in 't Hout on American ADI splitting](https://arxiv.org/abs/1309.0110) and [Longstaff and Schwartz on least-squares exercise](https://doi.org/10.1093/rfs/14.1.113) give two complementary treatments of early exercise.
- [Deribit inverse options](https://support.deribit.com/hc/en-us/articles/31424939096093-Inverse-Options) and the [public options collection guide](https://docs.deribit.com/articles/options-data-collection-best-practices) specify the market conventions and snapshot endpoint.
- [Derman's notes on hedging the smile](https://emanuelderman.com/wp-content/uploads/2013/09/smile-lecture11.pdf) discuss the local projection idea. Here the state variable is variance, which determines the units of the hedge correction.

The grid sizes, regression features, tail interval, data filters, parameter bounds, seeds and test allowances are choices made in this repository. Use [the experiment scripts](../scripts) and [the tests](../tests) to challenge them.
