#set math.equation(numbering: "(1)")
#let nonum(body) = math.equation(block: true, numbering: none, body)

= 3. In-context linear regression

== 3.1 Nested multi-task data distributions

For a task $t in RR^D$, sequences are drawn from $q(S | t)$:

#nonum($ S = (x_1, y_1, ..., x_K, y_K) in (RR^D times RR)^K $)

where $x_k tilde.op q(x) = cal(N)(0, I_D)$ and $y_k tilde.op q(y | x_k, t) = cal(N)(t^top x_k, sigma^2)$, with $K = 16$, $D = 8$, $sigma^2 = 0.125$.

The unconditional distribution is $q(S) = q(S | t) q(t)$. A dataset $cal(D) = {S^i}_(i=1)^N tilde.op q(S)$ is sampled via $t^i tilde.op q(t)$, then $S^i tilde.op q(S | t^i)$.

Fix $t_1, t_2, ... tilde.op cal(N)(0, I_D)$. For $M in NN$:

#nonum($ cal(T)_M = {t_1, ..., t_M}, quad q_M (t) = "Uniform"(cal(T)_M) $)

and $cal(T)_infinity = {t_1, ...}$, $q_infinity (t) = cal(N)(0, I_D)$. The task sets are nested:

#nonum($ cal(T)_1 subset.eq cal(T)_2 subset.eq dots.c subset.eq cal(T)_infinity $)

== 3.2 Mean squared error objective

With context $S_(<= k) = (x_1, y_1, ..., x_(k-1), y_(k-1), x_k)$ and label $y_k$, the per-token empirical loss is

$ ell_(N,k)(f) = 1/N sum_(i=1)^N (f(S^i_(<= k)) - y^i_k)^2 $ <eq-token-loss>

Averaging over context lengths:

$ ell_N (f) = 1/K sum_(k=1)^K ell_(N,k)(f) $ <eq-emp-loss>

Population loss:

$ ell(f) = EE_(S tilde.op q) [1/K sum_(k=1)^K (f(S_(<= k)) - y_k)^2] $ <eq-pop-loss>

== 3.3 Idealized in-context linear regression predictors

*Predictor 1 (dMMSE).* For $M in NN$ and $k = 1, ..., K$, $g_k^M : (RR^D times RR)^k times RR^D -> RR$,

$ g_k^M (x_1, y_1, ..., x_k) = (hat(t)_k^M)^top x_k $ <eq-dmmse>

with task estimate

#nonum($ hat(t)_k^M = (sum_(m=1)^M exp(-1/(2 sigma^2) sum_(j=1)^(k-1) (y_j - t_m^top x_j)^2) t_m) / (sum_(m=1)^M exp(-1/(2 sigma^2) sum_(j=1)^(k-1) (y_j - t_m^top x_j)^2)) $)

*Predictor 2 (ridge).* For $k = 1, ..., K$, $g_k^infinity : (RR^D times RR)^k times RR^D -> RR$,

$ g_k^infinity (x_1, y_1, ..., x_k) = (hat(t)_k^infinity)^top x_k $ <eq-ridge>

where $hat(t)_1^infinity = 0$, and for $k > 1$

#nonum($ hat(t)_k^infinity = (X^top X + sigma^2 I_D)^(-1) X^top Y $)

with $X = (x_1^top, ..., x_(k-1)^top)$ and $Y = (y_1, ..., y_(k-1))$.

*Optimality.* For fixed context, as $M -> infinity$:

#nonum($ hat(t)_k^M limits(-->)^"a.s." hat(t)_k^infinity $)
