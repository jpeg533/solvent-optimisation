# Solvent Combinations

This page discusses the mathematics behind combining solvents to achieve some target properties (or as close to as possible). This will be written from a mathematical perspective, and as such will abstract away the chemistry concepts, although the intention is for it to be clear what the results mean in terms of the chemistry.

_NOTE: THIS IS CURRENTLY A WORK IN PROGRESS_

_Note that throughout, vectors are considered to be column vectors, unless stated otherwise._

## Problem Set-Up

We consider a solvent to be a vector, $\mathbf{a} \in \mathbb{R}^d$, where $d$ is the number of solvent properties (3 in our case). Let $\mathbf{t} = (t_1, t_2, ..., t_d) \in \mathbb{R}^d$ be the vector representing the target solvent properties, i.e. $t_i$ is the desired value for property $i$. Now, let

$$
S = \{\mathbf{a}_1, \mathbf{a}_2, ..., \mathbf{a}_n\} \subset \mathbb{R}^d,
$$

where each $\mathbf{a}_i$ is one of our available solvents. Then, the problem of combining solvents to get as close as possible to some target properties, can be described mathematically as seeking a convex combination of $S$ which achieves the target vector $\mathbf{t}$. Formally, we seek $\mathbf{w} \in \mathbb{R}^n$, such that: 

$$
\sum_{i=1}^n w_i\mathbf{a}_i = \mathbf{t}
$$

subject to,

$$
\sum_{i=1}^nw_i = 1, \ \ w_i \geq 0\ \ \forall\ i.
$$

Or, equivalently, defining

$$
A = \begin{pmatrix}
a_{1,1} & a_{1,2} & ... & a_{1,d}\\
a_{2,1} & a_{2,2} & ... & a_{2,d}\\
\vdots \\
a_{n,1} & a_{n,2} & ... & a_{n,d}
\end{pmatrix},
$$

to be the matrix formed from having each vector $\mathbf{a}_i$ as row $i$, we have:

$$
A^T\mathbf{w} - \mathbf{t} = 0,\ \ \mathbf{1}^T\mathbf{w} = 1,\ \ \mathbf{w} \in \mathbb{R}^n_{\geq 0}
$$

with $\mathbf{1}$ taken to be the $n$-dimensional vector of all ones. We will use the latter formulation from now on. 

Existence of a solution depends on whether $\mathbf{t} \in \text{Conv}(S)$, where $\text{Conv}(S)$ is the convex hull of $S$ (the set of all convex combinations of $S$). It can be set up as a linear programming (LP) problem, and if there is a feasible region, all points in this region are valid solutions.

### Tolerance
Practically, it may be that $\mathbf{t}$ can not be achieved exactly (it lies outside the convex hull of $S$), but it may be satisfiable to be within some margin of error. Let $\boldsymbol{\epsilon} \in \mathbb{R}^d_{\gt 0}$ be the tolerance vector, such that we are satisfied to be within $\epsilon_i$ of the target for each property $i$. Let

$$
B = \{\mathbf{y} \in \mathbb{R}^d : |\mathbf{y} - \mathbf{t}| \leq \boldsymbol{\epsilon}\}
$$

to be the bounding box. We then seek $\mathbf{w}$ such that $A^T\mathbf{w} \in B$, subject to the same conditions on $\mathbf{w}$ to satisfy a convex combination as above.

This can also be set-up as an LP problem, with points in the feasible region satisfying the tolerance condition.

### Minimising Distance
The above is not guaranteed to give the 'closest' point to $\mathbf{t}$ in the feasible region, for some definition of close. Furthermore, we may simply be interested in obtaining the closest possible point in the convex hull to $\mathbf{t}$. In order to do this, we need a metric for measuring closeness. We choose the $L_2$ norm. We can then set up a quadratic programming (QP) problem to minimise

$$
||A^T\mathbf{w} - \mathbf{t}||_2^2,
$$

subject to the convexity constraints - i.e. minime the sum of square differences between the fitted point and target.

This does not consider the tolerance vector, but this can be included as extra constraints, seeking to minimise the $L_2$ distance within the tolerance box (there is no guarantee the global minimum lies within the box). However, simply adding this as a constraint gives equal weighting to each property. If we have a non-uniform tolerance vector, we may wish for the objective function to consider this. For example, if $\boldsymbol{\epsilon} = (\xi, 2\xi, 2\xi)$, we wish to put more weighting on minimising the first property in the objective function, as the tolerance implies that this property is more important.

This can be achieved by defining a matrix $D = \text{diag}(\boldsymbol{\epsilon})$, the matrix with diagonal values according to the tolerance vector, and pre-multiplying by its inverse, $D^{-1} = \text{diag}(1/\boldsymbol{\epsilon})$, so that the objectve function becomes

$$
||D^{-1}(A^T\mathbf{w} - \mathbf{t})||_2^2. \tag{1}
$$

### Scaling Solvent Space

Rather than introducing $D^{-1}$ to the objective function, we can instead first scale the space of solvents and the target vector. We scale each solvent vector by left-multiplying by $D^{-1}$, $\tilde{\mathbf{a}} = D^{-1}\mathbf{a}$ (or all all at once by defining $\tilde{A} = AD^{-1}$). Then we have 

$$
\tilde{S} = \{\tilde{\mathbf{a}}_1, \tilde{\mathbf{a}}_2, ..., \tilde{\mathbf{a}}_n\} \subset \mathbb{R}^d.
$$

We do the same for the target vector, letting $\tilde{\mathbf{t}} = D^{-1}\mathbf{t}$. It is then straightforward to show that

$$
\tilde{\mathbf{t}} \in \text{Conv}(\tilde{S}) \iff \mathbf{t} \in \text{Conv}(S).
$$

Then, the objective function (1) for the QP is now simply

$$
||\tilde{A}^T\mathbf{w} - \tilde{\mathbf{t}}||_2^2,
$$

and the tolerance box $\tilde{B}$, is now

$$
\tilde{B} = \{\mathbf{y} \in \mathbb{R}^d : |\mathbf{y} - \tilde{\mathbf{t}}| \leq \mathbf{1}\},
$$

so the constraint becomes

$$
||\tilde{A}^T\mathbf{w} - \tilde{\mathbf{t}}||_\infty \leq 1.
$$

This is then ready for solution with a QP solver.

TODO: The tolerance box is assumed to use the same tolerance vector that is used to scale the objective function, however this need not be the case.

From this point onwards, we assume the scaling has been applied and drop the ~ for simplicity. The problems are equivalent for uniform tolerance vectors: the objective function is just scaled by a scalar so optimums are equivalent.

## Carathéodory's Theorem
It is likely that for even moderately large $n$, it will be impractical to combine $n$ solvents. However, we can prove mathematically that if the optimal fitted point is $\mathbf{b} = A^T\mathbf{w}^{\prime}$, then there is some $\mathbf{w}^*$, such that $\mathbf{b} = A^T\mathbf{w}^*$, with support of size at most $d + 1$. In the case of combining solvents, $d = 3$, so this is equivalent to saying that we can achieve the optimal combination with at most $4$ solvents.

This result comes from Carathéodory's theorem, which states that if a point $x$ lies in the convex hull of a set $P \subset \mathbb{R}^d$, then $x$ can be written as the convex combination of $d+1$ or fewer points in $P$. Note that the convex hull of a set $P$ is equivalent to the set of all convex combinations of points in $P$.

Therefore, setting $x = \mathbf{b}$ and $P = S$, this applies directly to our case, as $\mathbf{b}$ is a convex combination of points in $S$ and thus lies in the convex hull.

### Carathéodory reduction to $d+1$ points
Now say we have obtained $\mathbf{w}$, such that $\mathbf{p} = A^T\mathbf{w}$ is the optimal fitted point. The question thus remains as to how to find a vector $\mathbf{w}^*$, with support at most $d+1$, from $\mathbf{w}$ such that $A^T\mathbf{w}^* = A^T\mathbf{w} = \mathbf{p}$. We define $\text{supp}(\mathbf{x})$ to be equal to the support of $\mathbf{x}$, i.e., the number of non-zero entries.

If $\text{supp}(\mathbf{w}) \leq d+1$ then we are done, so assume that $\text{supp}(\mathbf{w}) = m > d+1$. Let $\mathbf{x}_1, ..., \mathbf{x}_m$ be the corresponding vectors in $S$ with non-zero weights, and let $\lambda_1, ..., \lambda_m$ be the corresponding non-zero entries in $\mathbf{w}$, i.e.:

$$
\mathbf{p} = \sum_{i=1}^m \lambda_i\mathbf{x}_i,\ \ \lambda_i > 0,\ \ \sum_{i=1}^m\lambda_i = 1.
$$

Then, consider the set of $m - 1$ vectors, $\{\mathbf{x}_i - \mathbf{x}_1|i = 2, ..., m\}$. Since each vector $\mathbf{x}_i \in \mathbb{R}^d$, and $m - 1> d$ these vectors are linearly dependent. Hence there exists $\mu_i$ not all zero, such that

$$
\sum_{i=2}^m\mu_i(\mathbf{x}_i - \mathbf{x}_1) = 0
$$

Then, define $\mu_1 = -\sum_{i=2}^m\mu_i \implies \sum_{i=1}^m\mu_i = 0$ (2). Expanding the above gives $\sum_{i=1}^m\mu_i\mathbf{x}_i = 0$ (3).

To find $\boldsymbol{\mu} = (\mu_1, ..., \mu_m)$ that satisfies (2) and (3), we seek a vector in the null space of

$$
M = \begin{pmatrix}
\mathbf{x}_1 & \mathbf{x}_2 & ... & \mathbf{x_m} \\
1 & 1 & ... & 1
\end{pmatrix}, \tag{4}
$$

with columns the vectors $\mathbf{x}_i$ appended with a $1$. This can be found with Gaussian elimination or singular value decomposition.

Now, since $\mu_i$ are not all zero, and they sum to $0$, there exists some index $j$, such that $\mu_j > 0$. Let

$$
r^* = \min_{i: \mu_i > 0} \frac{\lambda_i}{\mu_i}.
$$

Then let $\lambda_i^* = \lambda_i - r^*\mu_i$. $\lambda_i^*$ are all still non-negative by the minimality of $r^*$, and

$$
\sum_{i=1}^m\lambda_i^* = \sum_{i=1}^m\lambda_i -r^*\sum_{i=1}^m\mu_i = 1 - 0 = 1,
$$

where we have used property (2), while

$$
\sum_{i=1}^m\lambda_i^*\mathbf{x}_i = \sum_{i=1}^m\lambda_i\mathbf{x}_i -r^*\sum_{i=1}^m\mu_i\mathbf{x}_i = \mathbf{p} - 0 = \mathbf{p},
$$

using property (3). Furthermore, for the index/indices $k$ that achieve the minimality $r^*$, we have $\lambda_k^* = \lambda_k - \frac{\lambda_k}{\mu_k}\mu_k = 0$.

Hence, by setting $\mathbf{w^*}$ to have the updated weights $\lambda_i^*$, we have $\text{supp}(\mathbf{w^*}) \leq \text{supp}(\mathbf{w}) - 1$. We can then repeat until $\text{supp}(\mathbf{w^*}) \leq d+1$.

Note that this method for reducing the support can also be refitted as a proof of Carathéodory's theorem.

In practice, we can continue with the reduction until $M$ has full column rank, as if it does not, then there exists a non-trivial null-space and so another reduction can be carried out following the above.

### Special Case if $\mathbf{t} \notin \text{Conv}(S)$
We have shown that any convex combination of solvents can be achieved with at most $d + 1 (=4)$ points (solvents). However, if the target lies outside $\text{Conv}(S)$, then we can go one furhter and show that the optimal fitted point $\mathbf{b} = A^T\mathbf{w}$ that minimises $||\mathbf{b} - \mathbf{t}||_2^2$ can be achieved with a combination of at most $d$ points.

For our application, this means that either the target can be achieved exactly with at most $d+1=4$ solvents, or, if the target cannot be achieved exactly, a combination that is optimally close can be achieved with at most $d=3$ solvents.

This comes from the fact that the closest point in a convex hull to a point outside of it, must lie on the boundary of the convex hull. The boundary has dimension $d - 1$ (for intuition, think any point on the boundary of a 2D polygon lies on a 1D line, on which any point can be expressed as a convex combination of the two vertices), and then Carathéodory's theorem applies and we get a combination of at most $(d - 1) + 1 = d$ points. We prove this formally below.

_Firstly, we consider the unboxed case:_

Here we show that if $\mathbf{t} \notin \text{Conv}(S)$, then the optimum point $\mathbf{p} \in \text{Conv}(S)$, which minimises $f(\mathbf{y}) = ||\mathbf{y} - \mathbf{t}||_2^2,$ can be achieved with at most $d$ points in $S$.

__Proof__:

Let $P = \text{Conv}(S)$ and suppose $\mathbf{t} \notin P$. Let $\mathbf{p} \in P$ be an optimum point such that $f(\mathbf{p}) \leq f(\mathbf{y})\ \forall\ \mathbf{y} \in P$.

Let $\mathbf{y} \in P$, then consider $\mathbf{b} = \mathbf{p} + \theta(\mathbf{y} - \mathbf{p})$, $\theta \in [0,1]$, the parameterised segment from $\mathbf{p}$ to $\mathbf{y}$.

$\mathbf{b} \in P$ since $\mathbf{p}, \mathbf{y} \in P$ and $P$ is convex.

Let $\mathbf{a} = (\mathbf{t} - \mathbf{p})$. Then $\mathbf{b} - \mathbf{t} = \theta(\mathbf{y} - \mathbf{p}) - \mathbf{a}$, so expanding the square and using $f(\mathbf{p}) = ||\mathbf{a}||_2^2$ gives

$$
f(\mathbf{b}) - f(\mathbf{p}) = \theta\Big(\theta||\mathbf{y} - \mathbf{p}||_2^2 - 2\,\mathbf{a}\cdot(\mathbf{y} - \mathbf{p})\Big). \tag{5}
$$

Suppose $s = \mathbf{a}\cdot(\mathbf{y} - \mathbf{p}) > 0$. Then $\mathbf{y} \neq \mathbf{p}$, so $||\mathbf{y} - \mathbf{p}||_2^2 > 0$, and we may take $\theta = \min\left(1, s/||\mathbf{y} - \mathbf{p}||_2^2\right) \in (0, 1]$, the minimiser of (5) expressed as a function of $\theta \in (0, 1]$.

For this $\theta$, $\theta||\mathbf{y} - \mathbf{p}||_2^2 \leq s < 2s$, so the bracket in (5) is negative and, as $\theta > 0$, $f(\mathbf{b}) < f(\mathbf{p})$. This is a contradiction by minimality of $\mathbf{p}$ on $f$ over $P$. Hence

$$
\mathbf{a}\cdot(\mathbf{y} - \mathbf{p}) \leq 0 \implies \mathbf{a}\cdot\mathbf{y} \leq \mathbf{a}\cdot\mathbf{p}\ \ \forall\ \ \mathbf{y} \in P. \tag{6}
$$

Since $\mathbf{p} \in P$ and $\mathbf{t} \notin P$, we have $\mathbf{p} \neq \mathbf{t}$, so $\mathbf{a} \neq 0$, and we can then define $H = \{\mathbf{x} : \mathbf{a}\cdot\mathbf{x} = \mathbf{a}\cdot\mathbf{p}\}$ to be the $(d-1)$ dimensional affine hyperplane.

Since $\mathbf{p} \in P$, $\mathbf{p} = \sum_{i \in I}\lambda_i\mathbf{a}_i$, $\lambda_i > 0$, $\sum_{i \in I}\lambda_i = 1$, $\mathbf{a}_i \in S$. We now show that each $\mathbf{a_i} \in H$.

Let $c = \mathbf{a}\cdot\mathbf{p}$. Then,

$$
c = \mathbf{a}\cdot\left(\sum_{i \in I}\lambda_i\mathbf{a}_i\right) = \sum_{i \in I}\lambda_i\mathbf{a}\cdot\mathbf{a}_i. \tag{7}
$$
We have $\mathbf{a}\cdot\mathbf{a}_i \leq c$ for all $i$ by (6), but, since $\sum_{i \in I}\lambda_i = 1$ and $\lambda_i > 0$, the only way (7) holds is if this bound is met exactly, so $\mathbf{a}\cdot\mathbf{a}_i = c$ for all $i$. Hence $\mathbf{a}_i \in H$ for all $i$.

Hence, $\mathbf{p}$ lies in the convex hull of some points in $H$, which is $(d-1)$ dimensional, so we can apply Caratheodory's theorem and get $\mathbf{p}$ expressed as a combination of $d$ points. $\square$

---

_We now show that the result holds with the tolerance box constraint._

Here we show that if $\mathbf{t} \notin \text{Conv}(S)$, then the optimum point $\mathbf{p} \in \text{Conv}(S) \cap B$, which minimises $f(\mathbf{y}) = ||\mathbf{y} - \mathbf{t}||_2^2,$ can be achieved with at most $d$ points in $S$.

__Proof__:

Let $P = \text{Conv}(S)$ and let $Q = P \cap B \neq \empty$. Suppose $\mathbf{t} \notin P$. Let $\mathbf{p} \in Q$ be the optimum point such that $f(\mathbf{p}) \leq f(\mathbf{y})\ \forall\ \mathbf{y} \in Q$.

We first need to show that $\mathbf{p}$ lies on the boundary of $P$. If $P$ has no interior, i.e. lies within a $(d-1)$ dimensional plane, we are done. So suppose $P$ has an interior and that $\mathbf{p}$ is in the interior.

Then, there exists some ball $U$ around $\mathbf{p}$ such that $U \subset P$.

Note $\mathbf{p} \neq \mathbf{t}$ since $\mathbf{t} \notin P$. Then for small $\theta$, the point $\mathbf{b} = \mathbf{p} + \theta(\mathbf{t} - \mathbf{p})$ is in $U \subset P$.

$\mathbf{b} \in B$, since $\mathbf{p}, \mathbf{t} \in B$ and $B$ is convex. So $\mathbf{b} \in Q$. $f(\mathbf{b}) = (1 - \theta)^2f(\mathbf{p}) \lt f(\mathbf{p})$ since $\theta > 0$ and is small ($< 1$). This contradicts minimality of $\mathbf{p}$ over $Q$, so $\mathbf{p}$ must be on the boundary of $P$.

The supporting hyperplane theorem states that there is some $\mathbf{n} \neq 0$ s.t. $\mathbf{n}\cdot\mathbf{y} \leq \mathbf{n}\cdot\mathbf{p}$ for all $\mathbf{y} \in P$. Hence, steps (6) and (7) can be repeated from the above proof, with $\mathbf{n}$ in place of $\mathbf{a}$. $\square$

---

_Note that we can use the reduction from the previous section directly, even though we have $d$-dimensional vectors. This is because the column rank of the augmented matrix $M$ (4) will be at most $d$ when points are in $H$._

## Combinations with Fewer Components
This reduction does not apply to fewer components, and so if we desire a combination fewer than $d+1$ vectors from $S$, we must use an alternative approach. This is done by the following:
if $m < d + 1$, we select all subsets of $S$ of size $m$, of which there are $\binom{n}{m}$ (recall $|S| = n$). For each subset, we set up either the LP or QP problem discussed above, and record the results.

This is a brute-force search, and so can be computationally expensive. Some checks can be done to filter the subsets, for example if all vectors in the subset have value for element $i$ the same side of the target vector by a distance greater than the tolerance, no combination will yield a result within the tolerance. This prevents doing the expensive LP/QP solve for every subset.

If $m = 2$, then the optimal solution can be found directly.

