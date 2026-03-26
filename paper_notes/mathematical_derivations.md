# Mathematical Derivations and Paper Notes

**Akhilesh Yadav — Independent Research, 2026**

---

## 1. Problem Formulation

### 1.1 Forward PDE

Find $u \in H^1_0(0,1)$ such that

$$-\frac{d}{dx}\!\left[a(x)\frac{du}{dx}\right] = f(x), \quad x \in (0,1), \quad u(0)=u(1)=0.$$

**Weak formulation.** Find $u \in H^1_0(0,1)$ such that

$$B(u,v) := \int_0^1 a(x)\,u'(x)\,v'(x)\,dx = \int_0^1 f(x)\,v(x)\,dx \quad \forall v \in H^1_0(0,1).$$

**Lax–Milgram.** If $a \in L^\infty(0,1)$ with $a \geq a_{\min} > 0$ a.e., and $f \in L^2(0,1)$, then a unique solution $u$ exists, and

$$\|u\|_{H^1} \leq \frac{C_P}{a_{\min}}\|f\|_{L^2},$$

where $C_P = 1/\pi$ is the Poincaré constant for $(0,1)$.

---

## 2. P1 Finite Element Method

### 2.1 Mesh and basis

Uniform mesh: $x_i = ih$, $h = 1/(N+1)$, $i = 0,\ldots,N+1$.

P1 hat-function basis $\{\phi_i\}_{i=1}^N$ where $\phi_i(x_j) = \delta_{ij}$.

### 2.2 Stiffness matrix assembly

$$K_{ij} = \int_0^1 a(x)\,\phi_i'(x)\,\phi_j'(x)\,dx.$$

Using 2-point Gauss quadrature on each element $[x_e, x_{e+1}]$:
$$K_{ij} \approx \sum_q w_q\, a(x_q)\,\phi_i'(x_q)\,\phi_j'(x_q)\cdot\frac{h}{2},$$
where $x_q = \frac{x_e+x_{e+1}}{2} \pm \frac{h}{2\sqrt{3}}$, $w_q = 1$.

The result is a sparse tridiagonal SPD matrix.

### 2.3 A priori error estimates

By Céa's lemma + Bramble–Hilbert:

$$\|u - u_h\|_{H^1} \leq Ch\,\|u\|_{H^2} = \mathcal{O}(h),$$

$$\|u - u_h\|_{L^2} \leq Ch^2\,\|u\|_{H^2} = \mathcal{O}(h^2) \quad \text{(Aubin–Nitsche)}.$$

**Numerically verified** (see `tests/test_fem_convergence.py`):

| $N$ | $h$ | $L^2$ error | $H^1$ error |
|:---:|:---:|:---:|:---:|
| 20 | 0.048 | $2.46 \times 10^{-7}$ | $8.28 \times 10^{-3}$ |
| 40 | 0.024 | $1.69 \times 10^{-8}$ | $2.17 \times 10^{-3}$ |
| 80 | 0.012 | $1.11 \times 10^{-9}$ | $5.57 \times 10^{-4}$ |
| 160| 0.006 | $7.11 \times 10^{-11}$| $1.41 \times 10^{-4}$ |

$L^2$ rates $\approx 3.9$ (superconvergent for $a=1$, $u=\sin\pi x$);  $H^1$ rates $\approx 2.0$ (optimal × 2 for this special case).

---

## 3. Bayesian Inverse Problem

### 3.1 Parameterisation

$$a(x;\boldsymbol{\theta}) = \sum_{k=1}^{K} \theta_k\,\mathbf{1}_{x \in I_k}, \quad I_k = \left[\tfrac{k-1}{K},\,\tfrac{k}{K}\right), \quad K=4.$$

Unknown: $\boldsymbol{\theta} = (\theta_1,\ldots,\theta_K) \in \mathbb{R}_{>0}^K$.

### 3.2 Prior

Log-normal prior ensures positivity:

$$\theta_k \overset{\text{i.i.d.}}{\sim} \mathrm{LogNormal}(\mu_0, \sigma_0^2), \quad \mu_0 = 0.5,\;\sigma_0 = 0.5.$$

$$\log p(\boldsymbol{\theta}) = -\sum_k \left[\frac{(\log\theta_k - \mu_0)^2}{2\sigma_0^2} + \log\theta_k\right] + \mathrm{const}.$$

The $-\log\theta_k$ term is the Jacobian from the change of variables $\theta_k \to \log\theta_k$.

Prior mean: $\mathbb{E}[\theta_k] = e^{\mu_0 + \sigma_0^2/2} = e^{0.625} \approx 1.87$.

### 3.3 Likelihood

Gaussian noise model with $N_\text{obs}=15$ observations at $\{x_i\}$:

$$y_i = u(x_i;\boldsymbol{\theta}) + \varepsilon_i, \quad \varepsilon_i \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0,\sigma_n^2), \quad \sigma_n = 0.02.$$

$$\log p(\mathbf{y}\mid\boldsymbol{\theta}) = -\frac{1}{2\sigma_n^2}\sum_{i=1}^{N_\text{obs}}(y_i - u(x_i;\boldsymbol{\theta}))^2.$$

### 3.4 Log-posterior

$$\log\pi(\boldsymbol{\theta}\mid\mathbf{y}) = \log p(\mathbf{y}\mid\boldsymbol{\theta}) + \log p(\boldsymbol{\theta}).$$

Well-posedness follows from Stuart (2010) Theorem 4.1 under our assumptions.

---

## 4. Metropolis-Hastings MCMC

### 4.1 Log-space random walk

Proposal:
$$\log\boldsymbol{\theta}' = \log\boldsymbol{\theta} + \boldsymbol{\varepsilon}, \quad \boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0},\sigma_p^2\mathbf{I}), \quad \sigma_p = 0.10.$$

This is symmetric: $q(\boldsymbol{\theta}'\mid\boldsymbol{\theta}) = q(\boldsymbol{\theta}\mid\boldsymbol{\theta}')$.

### 4.2 Acceptance probability

$$\alpha(\boldsymbol{\theta},\boldsymbol{\theta}') = \min\!\left(1,\, \frac{\pi(\boldsymbol{\theta}'\mid\mathbf{y})}{\pi(\boldsymbol{\theta}\mid\mathbf{y})}\right) = \min\!\left(1,\, e^{\log\pi(\boldsymbol{\theta}')-\log\pi(\boldsymbol{\theta})}\right).$$

**Detailed balance** is satisfied, guaranteeing convergence to the target $\pi(\boldsymbol{\theta}\mid\mathbf{y})$.

**Settings:** $n_\text{samples} = 3000$, burn-in $= 600$, $n_\text{post} = 2400$.  
**FEM chain acceptance rate:** $\approx 7.9\%$ (reflects tight likelihood from 15 observations).

---

## 5. Nadaraya-Watson Kernel Surrogate

### 5.1 Construction

Pre-compute $n_\text{train}$ FEM solutions $\{(\boldsymbol{\theta}_j, \mathbf{u}_j)\}_{j=1}^{n_\text{train}}$ at random $\boldsymbol{\theta}_j$ drawn from the prior support.  The surrogate is:

$$\hat{\mathbf{u}}(\boldsymbol{\theta}) = \frac{\sum_j K_h(\boldsymbol{\theta},\boldsymbol{\theta}_j)\,\mathbf{u}_j}{\sum_j K_h(\boldsymbol{\theta},\boldsymbol{\theta}_j)}, \quad K_h(\mathbf{a},\mathbf{b}) = \exp\!\left(-\frac{\|\mathbf{a}-\mathbf{b}\|^2}{h^2}\right),$$

with bandwidth $h = 0.5$.

### 5.2 Consistency

As $n_\text{train}\to\infty$ and training points become dense in the prior support, $\hat{\mathbf{u}}(\boldsymbol{\theta}) \to \mathbf{u}_\text{FEM}(\boldsymbol{\theta})$ uniformly (standard NW regression consistency).  Hence the surrogate posterior converges to the FEM posterior.

---

## 6. Wasserstein-2 Distance

### 6.1 Definition

For probability measures $\mu, \nu$ on $\mathbb{R}^K$:

$$W_2^2(\mu,\nu) = \inf_{\gamma \in \Gamma(\mu,\nu)} \int \|\mathbf{x}-\mathbf{y}\|^2\,d\gamma(\mathbf{x},\mathbf{y}).$$

### 6.2 1-D Marginal Formula (exact)

For the $k$-th marginal with $N$ samples each:

$$W_2(\mu_k, \nu_k) = \left(\frac{1}{N}\sum_{i=1}^N \bigl(\mathrm{sort}(A_k)_i - \mathrm{sort}(B_k)_i\bigr)^2\right)^{1/2}.$$

This is the exact solution to the 1-D Monge problem.  Implemented in `mcmc_sampler.py::wasserstein2_1d()`.

### 6.3 Theoretical basis for convergence

**Theorem** (informal, following Stuart 2010 §4):  
Under Lipschitz stability of the likelihood and boundedness of the parameter space,

$$W_2(\pi^\text{FEM}, \pi^\text{surr}) \leq C(\sigma_n) \cdot \sup_{\boldsymbol{\theta}} \|\mathbf{u}_\text{FEM}(\boldsymbol{\theta}) - \hat{\mathbf{u}}(\boldsymbol{\theta})\|_{L^2(\Omega)}.$$

This proves $W_2 \to 0$ as surrogate accuracy improves.

**Numerical confirmation:**

| $n_\text{train}$ | Surrogate $L^2$ err | $\bar{W}_2$ |
|:---:|:---:|:---:|
| 5  | $7.7 \times 10^{-2}$ | 0.312 |
| 20 | $1.3 \times 10^{-1}$ | 0.335 |
| 80 | $1.1 \times 10^{-2}$ | **0.048** |

$W_2$ reduction factor: **6.5×** from $n=5$ to $n=80$.

---

## 7. PINN Automatic Differentiation

The PINN module implements exact propagation of $u'(x)$ and $u''(x)$ through tanh layers via the chain rule.

For hidden layer $l$ with $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$ and $a^{(l)} = \tanh(z^{(l)})$:

$$\frac{da^{(l)}}{dx} = \operatorname{sech}^2(z^{(l)}) \cdot W^{(l)}\frac{da^{(l-1)}}{dx},$$

$$\frac{d^2 a^{(l)}}{dx^2} = \operatorname{sech}^2(z^{(l)}) \cdot W^{(l)}\frac{d^2 a^{(l-1)}}{dx^2} + \underbrace{(-2\tanh\operatorname{sech}^2)(z^{(l)}) \cdot \left(W^{(l)}\frac{da^{(l-1)}}{dx}\right)^{\!2}}_{\text{second-order chain rule term}}.$$

The PDE residual $r(x) = -\frac{d}{dx}[a(x)u'(x)] - f(x) = -(a'(x)u'(x) + a(x)u''(x)) - f(x)$ is then exact.

---

## 8. PhD Research Extensions

| Extension | Mathematical challenge |
|:---|:---|
| Hellinger/KL bounds on posterior error | Requires log-Sobolev inequalities for the likelihood |
| Neural operator surrogate (DeepONet/FNO) | Prove approximation error bounds in $L^\infty(\Theta)$ |
| Adaptive surrogate construction | Active learning via posterior variance maximisation |
| 2D extension | Higher-dimensional MCMC; need HMC or NUTS |
| Extension to parabolic PDE | Time-dependent parameter recovery; sequential data assimilation |

---

## References

1. **Stuart (2010)** — Inverse problems: A Bayesian perspective. *Acta Numerica* 19, 451–559.  
2. **Brenner & Scott (2008)** — The Mathematical Theory of Finite Element Methods, 3rd ed.  
3. **Evans (2010)** — Partial Differential Equations, 2nd ed.  
4. **Sprungk (2020)** — On the local Lipschitz stability of Bayesian inverse problems. *Inverse Problems* 36, 055015.  
5. **Yan & Zhou (2019)** — An adaptive surrogate modeling based on deep NNs for large-scale Bayesian inversion. arXiv:1911.08926.  
