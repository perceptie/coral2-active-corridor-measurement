# CORAL 2.0 · From corridor evidence to a physical service start

These extended arguments for CORAL use LaTeX with `amsmath` and `amssymb`. They follow the measurement from the first registered view to admission of a clearing or grasping command. The notation and numbering are local to these proofs. The first argument below gives the capture limits used in the article. The closure proof and the scene-level partition together give the article's single-lock bound. The remaining sections give the coverage, clearing and admission results.

## Position error and the last feasible grasp

Fix an initial upright mug in the simulator. Let $r\in[28,32]$ be its radius in millimetres and let $\Delta$ be the measured horizontal centre minus its reference value. For a library entry with orthonormal horizontal axes $u,v$ and opening $w\in\{82,85\}$, put $a=-u^\top\Delta$ and $b=-v^\top\Delta$. Every library height intersects the mug flank with the specified vertical margins. The [capture test](../code/simulator/coral/physics_push_grasp.py) reduces to

$$
r-64<a<6,\qquad |b|<w/2-r .
$$

The closest edge of this open rectangle lies 6 mm from the origin. The rear and lateral margins are at least 32 and 9 mm. Thus every entry passes capture when $\|\Delta\|_2<6$, and $\Delta=-6u$ exhibits failure at the boundary for the chosen entry. At the other extreme, $|a|<36$ and $|b|<14.5$ give $\|\Delta\|_2<\sqrt{36^2+14.5^2}$ for any passing entry. Neither calculation accounts for obstacles.

Let $A_s(\Delta)$ indicate that some entry passes both capture and the continuous collision test in scene $s$. It is evaluated afresh over all 48 motions, including any feasible motions newly available after the displacement. Compare $A_s(\Delta)$ with $A_s(-\Delta)$ for measured offsets strictly inside the capture radius. Every deterministic rule depending only on $s$ and $\|\Delta\|_2$ assigns the same label to both positions. Each discordant pair therefore contributes at least one error over the two positions. This observation also holds for non-monotone rules. It concerns a geometric test using the same length twice. It assigns no probability to the reflected position.

The [geometric audit](../supplementary/geometry_audit.py) checks analytical and simulator capture masks on the first estimates and confirms all 48 capture tests at their unrounded reflections inside the ball. The [ordering audit](../supplementary/radial_audit.py) asks a different question using only recorded positions. If a smaller error loses all paths while a larger error retains one, an upper threshold on the norm cannot classify both correctly for that bay. These two audits do not use path certificates from the online map. The map samples a finite translated template. Some cell centres inside the open-hand sweep can lie outside this template.

## Extended decision arguments

```latex
\section{Corridor evidence, clearing and execution}
\label{sec:coral2-theory}

\subsection{What a closed corridor family implies}
In one shelf bay, fix the gripper, kinematics, target registration,
finite candidate library and modeled motion phases. Passive sensing
leaves the scene static. Write
\begin{equation}
 \mathcal G_m=\{g_1,\ldots,g_K\},\qquad
 \varnothing\ne\mathcal C(g)\subseteq\mathcal X_m ,
 \label{eq:c2-family}
\end{equation}
where $m$ indexes the bay, $K\ge1$ counts admissible candidates,
$g_k$ is candidate $k$, $g$ denotes any candidate, $\mathcal X_m$
is its bay's finite voxel grid, and $\mathcal C(g)$ is the
collision-tested sweep with authorized target contact excluded.
Kinematically invalid candidates have already been removed.
Walls and forbidden target contacts are permanent blockers.
A blocking witness must establish a collision on the modeled sweep.
A voxel shared only through discretization must pass a sound geometric
intersection test before serving as a physical witness. Clearance of
the sweep alone does not establish stable extraction.

\noindent\textbf{Proposition 1 (Closure, direct-grasp value and sequential testing).}
With exact, correctly registered semantic rays and a consistent
accumulating map, blocked sweeps remain blocked. Once every sweep
has a witness, the gross value of passive information for direct-grasp
selection is zero. With noisy observations, the following sequential
test controls erroneous family closure throughout a fixed registration.

\emph{Proof for exact observations.} Track the evidence by
\begin{equation}
 \left\{\begin{aligned}
  W_{t+1}&=W_t\cup H_{t+1},\\
  \mathcal G_{t+1}^{\mathrm{blk}}
   &=\{g\in\mathcal G_m:\mathcal C(g)\cap W_{t+1}\ne\varnothing\}.
 \end{aligned}\right.
 \label{eq:c2-witness}
\end{equation}
where $t\ge0$ indexes views, $W_t$ collects sound obstacle and permanent witnesses by $t$,
$H_{t+1}$ collects newly revealed obstacle hits, and
$\mathcal G_t^{\mathrm{blk}}$ is the blocked family. The inclusion
$W_t\subseteq W_{t+1}$ preserves each old intersection. At closure,
every scene compatible with the history contains a collision for every
candidate. Exact passive measurements only restrict that set of scenes.
Define the direct decision and its gross value of information (VOI) by
\begin{equation}
 \left\{\begin{aligned}
 J_{\mathrm{dir}}(b)&=\max_{a\in\mathcal G_m\cup\{\bot\}}
                             \mathbb E_b[U(a,s)],\\
 \mathrm{VOI}_{\mathrm{dir}}&=
          \mathbb E[J_{\mathrm{dir}}(b_T)\mid b_t]-J_{\mathrm{dir}}(b_t).
 \end{aligned}\right.
 \label{eq:c2-voi}
\end{equation}
where $b$ is a belief supported on compatible scenes $s$, $a$ is
a terminal decision, $U$ its integrable utility, $\bot$ is abstention
with payoff zero, and $b_T$ is the updated belief at any almost surely
finite passive stopping time $T\ge t$. The expectation uses the given
history-based view policy. An infeasible attempt has nonpositive
utility in each scene. Abstention therefore achieves the optimum zero
before and after the views. A view may still identify a better push.

\emph{Proof for noisy observations.} Fix $s$ and an initial locked
history retaining a truly clear sweep. Use the history filtration
$(\mathcal F_t)_{t\ge0}$, where $\mathcal F_t$ contains the information
through post-lock frame $t$, including all past selection decisions
and their available randomization. Conditional probabilities below
fix $s$ and this initial history. The locking
frames contribute no test evidence. For each candidate choose
\begin{equation}
 0<p_0<1,\quad p_0\le\beta_t(g)\le1,\quad 0\le X_t(g)\le1 ,
 \label{eq:c2-null}
\end{equation}
where $p_0$ bounds the conditional mean blocking score on a genuinely
clear sweep, $\beta_t(g)$ is a predictable bet chosen before the new
semantic evidence, and $X_t(g)$ is the corridor-level score of the
actual selection rule. Require $\mathbb E[X_t(g)\mid\mathcal F_{t-1},s]
\le p_0$ for each clear sweep on each tested step. If current depth
selects exposure or a bin before its labels are used, require the bound
also conditional on that geometry, acceptance and the chosen bin,
or calibrate the entire selected-frame event directly.
An unexposed sweep receives factor one.

For informative frames set
\begin{equation}
 \left\{\begin{aligned}
 L(x,\beta)&=\frac{1-\beta}{1-p_0}
              +\frac{x(\beta-p_0)}{p_0(1-p_0)},\\
 E_0(g)&=1,\qquad E_t(g)=E_{t-1}(g)L(X_t(g),\beta_t(g)).
 \end{aligned}\right.
 \label{eq:c2-test}
\end{equation}
where $L$ is the evidence factor, $x$ and $\beta$ are its score and
bet arguments, and $E_t(g)$ is the cumulative evidence. With all
frames informative, $E_t(g)=\prod_{\tau=1}^t L(X_\tau(g),\beta_\tau(g))$,
where $\tau$ indexes successive factors. The factor interpolates between $(1-\beta)/(1-p_0)$
and $\beta/p_0$, both nonnegative. For conditional mean $\mu\le p_0$,
its conditional expectation is
$1+(\beta-p_0)(\mu-p_0)/[p_0(1-p_0)]\le1$.
Conditioning first on any admitted geometry and then on the past
also covers skipped frames. Thus $E_t(g)$ is a nonnegative test
supermartingale under its clear-sweep null.

Choose $g^*$ as the lowest-index truly clear sweep for the fixed
scene and lock. Simultaneous family closure implies that its current
evidence has crossed. Ville's inequality \cite{c2howard} gives
\begin{equation}
 \begin{aligned}
 &\Pr\!\left(\exists t\ge1:
      \min_{g\in\mathcal G_m}E_t(g)\ge1/\alpha_{\mathrm{cert}}\mid s\right)\\
 &\quad\le\Pr\!\left(\exists t\ge1:
         E_t(g^*)\ge1/\alpha_{\mathrm{cert}}\mid s\right)
 \le\alpha_{\mathrm{cert}},
 \end{aligned}
 \label{eq:c2-ville}
\end{equation}
where $0<\alpha_{\mathrm{cert}}<1$ is the epoch's false-closure
budget and $\Pr$ denotes probability under the sensing policy.
Indeed, stopping at the first crossing or a finite horizon preserves
expected wealth at most one. A crossing contributes at least
$1/\alpha_{\mathrm{cert}}$ there. Increasing the horizon gives
the claim. This single-witness argument permits arbitrary dependence
between corridors and incurs no factor $K$. It controls simultaneous
closure. An alarm on \emph{any} corridor would test a different event.
Evidence can fall after a new view. Exact monotonicity and zero VOI
apply to sound geometric witnesses.

The fractional test accommodates a block's raw obstacle-label fraction.
For a binary score, the null concerns the whole event that any eligible
bin reaches support. Predictable betting can change power. Empirical
mean flip rates do not establish the selected event's conditional
bound. A nonnegative pathwise reduction of a factor or an extra
corroboration gate preserves the upper bound. A tactile exclusion can
be included if sound for the excluded sweep. Heuristic fused or clipped
voxel log odds used for planning have no such guarantee by themselves.
A push discards the old evidence. Re-registration also starts a new
test. To control the chance of any error over multiple tests, allocate
valid conditional budgets with cumulative spend within the required
risk limit, including registration losses when bounding scene risk.
\hfill$\square$

\subsection{Registration and the semantic observation boundary}
\noindent\textbf{Theorem 2 (Scene-level false closure).}
Fix a scene whose family at the true target pose contains a physically
feasible candidate. Count an operational false closure whenever the
controller declares the bay closed before the next physical change.
Define
\begin{equation}
 \left\{\begin{aligned}
 R_{\mathrm{loss}}&=
 \{\mathcal G_m(\hat\theta_m)\text{ retains no feasible sweep}\},\\
 \delta_{\mathrm{reg}}&=\Pr(R_{\mathrm{loss}}\mid s),
 \end{aligned}\right.
 \label{eq:c2-reg}
\end{equation}
where $\hat\theta_m$ is the locked pose, $\mathcal G_m(\hat\theta_m)$
its family, $R_{\mathrm{loss}}$ the event that registration loses all
feasible sweeps, and $\delta_{\mathrm{reg}}$ its probability. Initially
condition on a lock being made.
Let $F_{\mathrm{close}}$ denote an operational false closure at any
post-lock step. If Proposition~1 applies at each retaining lock
history, then
\begin{equation}
 \Pr(F_{\mathrm{close}}\mid s)\le
     \delta_{\mathrm{reg}}+(1-\delta_{\mathrm{reg}})\alpha_{\mathrm{cert}}.
 \label{eq:c2-risk}
\end{equation}
\emph{Proof.} Split by $R_{\mathrm{loss}}$. Its contribution is at
most $\delta_{\mathrm{reg}}$. On its complement choose the fixed
clear witness for that lock and apply \eqref{eq:c2-ville}. Averaging
over retaining histories contributes at most
$(1-\delta_{\mathrm{reg}})\alpha_{\mathrm{cert}}$. This bound is sharp
given these two conditional constraints because closure with probability
one on loss and $\alpha_{\mathrm{cert}}$ on retention attains it.
If a bay can remain unregistered, it cannot declare closure before
lock. Unconditionally its contribution is zero on that branch.
With $\delta_{\mathrm{reg}}$ defined as the unconditional mass of a
losing lock, the same bound holds since the retaining-lock mass is at
most $1-\delta_{\mathrm{reg}}$. \hfill$\square$

\noindent\textbf{Corollary 2.1 (Three semantic error models).}
Local majority controls independent pixel noise on a homogeneous
surface. Geometric consensus can control transient patches when
repeated views identify the same pose with positive clearance margin.
A persistent semantic ambiguity can survive every passive view.

\emph{Level 0.} Take $n$ valid, same-class neighboring pixels, where
$n\ge1$ counts distinct samples and each is flipped independently with
common probability $0\le\eta<1/2$. Majority error requires at least half
the samples wrong, including any tie decided against the true class.
For the number $Z$ of flips, exponential Markov with
$z=(1-\eta)/\eta>1$ gives
\begin{equation}
 \Pr(Z\ge n/2)\le z^{-n/2}(1-\eta+\eta z)^n
       =[2\sqrt{\eta(1-\eta)}]^n .
 \label{eq:c2-major}
\end{equation}
where $z$ is the moment parameter for $0<\eta<1/2$. At $\eta=0$
the error probability is zero. The rate pertains to homogeneous
depth-compatible support. Across a true class boundary, a majority of
clean neighbors can have the opposite class.

\emph{Level 1.} Consider $h$ independently corrupted informative
views of the same bay, where $h\ge1$ is fixed before these labels
are seen. Within one frame a bounded silhouette patch may corrupt
every pixel of a local neighborhood. Suppose each view yields an
inlier pose proposal with probability at least $1-q$, where
$0\le q<1/2$. In local pose coordinates, inliers lie in a common
coordinate box about the true pose. Assume each position obtained
from that box after clipping and quantization has a feasible entry,
which may depend on position. Evaluate a fixed-horizon consensus lock. Suppose it returns a pose in that box
whenever a strict majority are inliers (the coordinate median is an
example). Then
\begin{equation}
 \delta_{\mathrm{reg}}\le [2\sqrt{q(1-q)}]^h .
 \label{eq:c2-patch}
\end{equation}
Indeed, each independent outlier indicator is dominated by an
independent Bernoulli variable with parameter $q$ by coupling through
independent uniform draws. A strict majority keeps the consensus in
the box. Applying \eqref{eq:c2-major} to the dominated count gives
the bound for this locking rule.

For a fixed registered surface visible in all $h$ views, let $q_i$
be the independent probability that view $i$ flips its binary label.
With correct correspondence, disagreement means at least two labels
differ. The probability of missing it is exactly
\begin{equation}
 \Pr(\text{all labels agree})
        =\prod_{i=1}^{h}q_i+\prod_{i=1}^{h}(1-q_i).
 \label{eq:c2-disagree}
\end{equation}
If $0<q_{\min}\le q_i\le q_{\max}<1$, where the two constants bound
the patch-hit probability, this is at most
$q_{\max}^h+(1-q_{\min})^h$. Conditional on a corrupted first view,
the probability of no later contradiction is just
$\prod_{i=2}^h q_i$. Independent frame draws and a patch-size bound
alone allow a critical surface to be covered in every frame. Inlier
probability, overlapping visibility and geometric margin are substantive
assumptions. The multi-view fit used in the shelf experiments applies
support, shape residual and center-motion gates. Its registration risk
is an empirical quantity unless those assumptions are established for
that estimator and its stopping rule.

\emph{Level 2.} Construct two bays with identical visible surfaces,
depth, radiance and occlusion from every admissible passive camera.
In the first, a surface patch is part of the target's authorized
contact region and its semantic output is persistently overwritten as
obstacle. In the second, an externally identical patch belongs to a
separate obstacle abutting the target and is correctly reported as
obstacle. The seam and mechanical attachment are hidden. Choose a
candidate that contacts this patch. The first world permits that
contact and the second forbids it. All other visible labels and each
sensor's conditional noise kernel agree between worlds. Use the same
random seed for the camera policy and sensor in both. Equal histories
select the same next view, which returns identical data. Induction
couples every finite transcript, including an adaptive stopping
decision. Consequently,
\begin{equation}
 P_{\mathrm{mis}}=P_{\mathrm{obs}},\qquad
 D_{\mathrm{KL}}(P_{\mathrm{mis}}\Vert P_{\mathrm{obs}})=0 ,
 \label{eq:c2-kl}
\end{equation}
where the two laws are those of the complete visual transcript under
a mislabeled target patch and a genuine obstacle, respectively, and
$D_{\mathrm{KL}}$ is Kullback--Leibler divergence. Every visual test
has the same alarm probability under the two laws. For equal scene
priors any binary identification rule therefore errs with probability
$1/2$. Distinguishing this pair requires information that distinguishes
its members, for example a tactile relative-motion measurement or a
trusted non-semantic shape or attachment prior excluding one world.
The same argument applies to reversing the two semantic labels. It
specifies an identifiability boundary for the allowed observation
channel. A persistent error with visible independent shape evidence
need not realize this construction. \hfill$\square$

\subsection{View selection at a fixed belief}
\noindent\textbf{Theorem 3 (Coverage, binary resolution and decisive views).}
For equal-cost views and frozen visibility, entropy and corridor
priorities, greedy corridor disambiguation gain (CDG) achieves the
classical cardinality-constrained coverage bound. Single-cell
revelation also has an exact decision interpretation.

Let $\mathcal U_t$ be unresolved cells and $\mathcal G_t^{\mathrm{amb}}$
the candidates having no blocker and at least one unknown. A candidate
with neither is certified in the exact model. Define
\begin{equation}
 \left\{\begin{aligned}
 w_t(u)&=\sum_{g\in\mathcal G_t^{\mathrm{amb}}}
             \pi_t(g)\,\mathbf1\{u\in\mathcal C(g)\},\\
 F_t(V)&=\sum_{u\in\bigcup_{v\in V} D_t(v)} w_t(u)H(p_t(u)).
 \end{aligned}\right.
 \label{eq:c2-cdg}
\end{equation}
where $u$ indexes a cell, $\pi_t(g)\ge0$ is a frozen corridor
priority, $\mathbf1$ denotes an indicator, and $w_t(u)$ is accumulated
priority. $V$ is a subset of the finite available view library,
$D_t(v)\subseteq\mathcal U_t$ is the predicted visible unknown mask
for view $v$, $p_t(u)$ is the cell occupancy probability, $H$ is
binary entropy in bits, and $F_t$ is the
weighted coverage. For example, the normalized priority of a sweep
can be proportional to $\exp(-|\mathcal C(g)\cap\mathcal U_t|/
|\mathcal C(g)|)$, where $|\cdot|$ denotes cardinality. With no
ambiguous corridors all weights vanish. We use
$H(p)=-p\log_2 p-(1-p)\log_2(1-p)$, where $p\in[0,1]$ and
$0\log_2 0=0$. Single-view CDG is $F_t(\{v\})$.

\emph{Proof.} The empty set covers zero mass. Adding a view contributes
the nonnegative mass of its newly covered cells. A larger selected
set leaves a subset of those cells, proving monotonicity and
submodularity. For a budget of $k_{\mathrm{view}}\ge1$ additions up
to the library size, let $A_i$ be the greedy set after $i$ additions
and $V^*$ an optimal feasible selection. Summing marginal gains
of the missing optimal views at $A_i$ dominates the optimality gap
by diminishing returns. There are at most $k_{\mathrm{view}}$ such
gains and the next greedy gain is at least their maximum. Thus
\begin{equation}
 \begin{aligned}
 F_t(A_{k_{\mathrm{view}}})&\ge
 [1-(1-1/k_{\mathrm{view}})^{k_{\mathrm{view}}}]F_t(V^*)\\
 &\ge(1-1/\mathrm e)F_t(V^*),
 \end{aligned}
 \label{eq:c2-greedy}
\end{equation}
where $\mathrm e=\exp(1)$ and iteration starts at $A_0=\varnothing$
\cite{c2nemhauser}. Recomputing the belief changes the set function.

For this binary calculation, every ambiguous sweep has at least one
unknown and all its known cells are clear. One blocker rejects it and
revealing the last free cell certifies it without a further score.
Under exact local revelation of one previously unknown cell in either
of its two states, let $d_t(u)$ count incident ambiguous sweeps and
$s_t(u)$ count those for which $u$ is the sole unknown. Only the
label of $u$ changes. A blocking outcome resolves all $d_t(u)$, and
a free outcome certifies exactly $s_t(u)$. Hence
\begin{equation}
 \mathbb E[N_{\mathrm{res}}\mid b_t,\text{reveal }u]
   =p_t(u)d_t(u)+(1-p_t(u))s_t(u),
 \label{eq:c2-resolution}
\end{equation}
where $N_{\mathrm{res}}$ counts previously ambiguous candidates
leaving that class. Positive incidence and $0<p_t(u)<1$ give strict
expected progress. A free outcome alone can leave every candidate
ambiguous. Summing this expression over a multi-cell view can count
one candidate more than once.

For separation, use one corridor containing $c\ge1$ unknown fair
independent occupancy bits, with one view revealing all $c$ along
distinct rays. Give each of $n_{\mathrm{dist}}\ge1$ other views a
disjoint block of $c+1$ off-corridor bits with the same independent
law. Each unused distractor has volumetric information gain (IG)
$c+1$ bits and the corridor view has $c$. Only the latter has
positive CDG when the corridor priority is positive. Both policies stop
at certification or closure. Independently of the revealed values,
\begin{equation}
 \frac{T_{\mathrm{IG}}}{T_{\mathrm{CDG}}}
  =n_{\mathrm{dist}}+1
  =\frac{|\mathcal U_t|+1}{c+1}
  \ge\frac{|\mathcal U_t|}{2c},
 \label{eq:c2-separation}
\end{equation}
where the two $T$'s count views to that decision and
$|\mathcal U_t|=c+n_{\mathrm{dist}}(c+1)$ initially. The inequality
uses $c+1\le2c$. This is a worst-case construction. \hfill$\square$

\noindent\textbf{Corollary 3.1 (Price-invariant views).}
Let $M=|\mathcal G_t^{\mathrm{amb}}|$ and $h_g=(1+|\mathcal C(g)\cap\mathcal U_t|)^{-1}$.
For $M>0$ write
\begin{equation}
 \left\{\begin{aligned}
 B_t(v)&=\frac{1}{M}\sum_{u\in D_t(v)}p_t(u)d_t(u),\\
 C_t(v)&=\sum_{u\in D_t(v)}(1-p_t(u))\tilde s_t(u),\\
 Q_{\omega}(v)&=\omega_{\mathrm{blk}}B_t(v)+
                  \omega_{\mathrm{cert}}C_t(v).
 \end{aligned}\right.
 \label{eq:c2-prices}
\end{equation}
where $B_t,C_t$ score falsification and near-certification coverage,
$\tilde s_t(u)=\sum_{g:u\in\mathcal C(g)}h_g/\sum_g h_g$
with both sums over ambiguous corridors,
$\omega=(\omega_{\mathrm{blk}},\omega_{\mathrm{cert}})$ is any
strictly positive pair of fleet weights, and $Q_{\omega}$ is its score.
The implementation weights incident ambiguous corridors inversely by
one plus their unknown counts for the near-certification channel and
normalizes the corridor mass to that of the blocking channel.
For $M=0$ both channels vanish.
This surrogate differs from the exact last-unknown count $s_t(u)$.

A candidate $v^*$ maximizes $Q_\omega$ for \emph{every} positive
weight pair if and only if it attains both coordinate maxima.
Indeed, every competitor's score gap is the weighted sum of the two
coordinate gaps. Nonnegative gaps suffice. A negative gap in one
coordinate wins for the competitor when its price ratio is sufficiently
large. Strict improvement in at least one coordinate against each other
candidate gives uniqueness. Ties in both coordinates persist at every
price and a fixed tie rule makes the choice reproducible.
Collinear channels with the same ordering are one sufficient geometry.

If $v^*$ is within additive $\varepsilon\ge0$ of both coordinate
maxima, the guaranteed result is
\begin{equation}
 \max_v Q_\omega(v)-Q_\omega(v^*)\le
       (\omega_{\mathrm{blk}}+\omega_{\mathrm{cert}})\varepsilon ,
 \label{eq:c2-epsilon}
\end{equation}
where $\varepsilon$ is measured in channel units before weighting.
This follows by bounding each competitor's two advantages.
For $0<\varepsilon<1$, profiles $(1,1-\varepsilon)$ and
$(1-\varepsilon,1)$ exchange rank when the price ratio crosses one.
Thus a nonzero tolerance alone cannot establish an exact maximizer.
Different occluders exposing disjoint corridor portions can produce
such a trade-off. The implemented camera uses reciprocal positive
weights with log weights clipped to $[-2,2]$, and adds
$0.2F_t(\{v\})$ to $Q_\omega(v)$. For all unrestricted positive weights, a common
maximizer of the full score must also maximize this third term
(take both prices to zero), as well as both channels (scale either
price to infinity). These three conditions also suffice.
\hfill$\square$

\subsection{From independent removals to coupled strokes}
\noindent\textbf{Proposition 4 (Depth-two unlocking in the observed dependency model).}
Fix a closed bay and disjoint, uniquely labeled observed obstacle
clusters. Exclude rows intersecting walls or unassigned obstacles.
For independent removal let
\begin{equation}
 I_{gj}=\mathbf1\{\mathcal C(g)\cap O_j\ne\varnothing\},\qquad
 B(g)=\{j:I_{gj}=1\},
 \label{eq:c2-incidence}
\end{equation}
where $O_j$ is observed cluster $j$, $1\le j\le J$ and $J\ge1$,
$I$ is the $K$ by $J$ incidence matrix, and $B(g)$ lists blockers
of eligible row $g$. A row is unlocked when all its confirmed
blockers are removed. An object set unlocking some row contains its
entire $B(g)$. With costs $c_j\ge0$, the cheapest such set costs
$\min_g\sum_{j\in B(g)}c_j$ over eligible rows, attained by one
minimizing row. A single removal unlocks exactly singleton rows
with its label. Scanning the rows costs $O(KJ)$ in either case.
A minimum over an empty feasible set is $+\infty$.

For coupled strokes use the observed push-dependency graph
\begin{equation}
 G_{\mathrm{dep}}=(\mathcal O_t,\mathcal A_{\mathrm{push}},E_{\mathrm{dep}}),
 \qquad \xi=(j,d)\in\mathcal A_{\mathrm{push}},
 \label{eq:c2-dep}
\end{equation}
where $\mathcal O_t=\{O_1,\ldots,O_J\}$ is the cluster set,
$\mathcal A_{\mathrm{push}}$ indexes up to $D_{\mathrm{dir}}\ge1$
directions $d$ per cluster, $\xi$ denotes a stroke, and
$(l,\xi)\in E_{\mathrm{dep}}$ means another cluster $O_l$
intersects the stroke's swept clearance footprint.
All incoming prerequisites must clear, so each action encodes a
conjunction (a directed hyperedge with those objects as its tail).
The physical conflict relation can contain cycles. Unrolling at
depths zero, one and two gives the directed acyclic search graph
called Dep-DAG.

\emph{Action semantics.} Besides incidence and the
$J\times J\times D_{\mathrm{dir}}$ binary conflict tensor, eligibility,
static stroke validity and nonnegative additive stroke costs are
given. In the removal abstraction a valid stroke moves just its source
object clear of its modeled incidences and footprints. Unmoved
objects and their remaining conflicts stay fixed. No new blockers of
a target sweep or planned stroke are created. In particular a usable
prerequisite stroke on $l$ clears $l$ from the follower's footprint
regardless of its own direction. Static tests encode target/wall
avoidance, entry and sufficient travel. The goal class is a singleton
row unlocked directly or by removing a single prerequisite and then
its blocker. Two independent blockers on one row are outside this
coupled goal class.

\emph{Proof and algorithm.} Scan the rows to mark the objects
appearing in eligible singleton rows. In a tensor pass record the
number of other conflicts per statically valid stroke and the identity
when unique. Compute
\begin{equation}
 c_{\mathrm{free}}(l)=
 \min_{d:\,(l,d)\ \mathrm{valid},\,P(l,d)=\varnothing}c_{ld},
 \label{eq:c2-pre}
\end{equation}
where $P(j,d)=\{l:(l,(j,d))\in E_{\mathrm{dep}}\}$ is the stroke's
prerequisite set and $c_{ld}$ is its cost. For each valid stroke
of a marked object, evaluate $c_{jd}$ if its conflict count is zero
and $c_{jd}+c_{\mathrm{free}}(l)$ if $P(j,d)=\{l\}$. Discard
strokes with more conflicts. Return a minimum finite candidate
and recover its strokes by saved indices.

A direct eligible stroke witnesses the first cost. With exactly one
prerequisite, a cheapest initially unobstructed stroke on that object
followed by the marked stroke witnesses the second. Conversely, one
first push can remove at most one distinct prerequisite. A feasible
two-step plan ending at a previously obstructed stroke must therefore
remove its unique prerequisite via an initially free stroke. If the
last stroke was already free, nonnegative costs make its direct plan
at least as cheap. These cases exhaust the stated goal class, including
zero-cost ties and unsolvable instances. The row pass, conflict pass
and two action scans take $O(KJ+J^2D_{\mathrm{dir}})$ time. Geometry
construction has its own cost. Only $O(JD_{\mathrm{dir}})$ extra
storage is needed beyond the supplied inputs.

Single-object pushes and absence of new target blockers alone do not
determine which prerequisite directions clear a follower. For example,
two initially free unit-cost strokes on a prerequisite can move it
within the follower footprint in one world and out of it in another.
The initial conflict tensor and corridor incidences can be identical.
Direction-specific post-push geometry or compatibility data are then
needed. The shelf planner samples six stroke directions and ranks
short plans by push count, then by unlock count and clearance.
The additive optimum above describes the observed removal abstraction.
After displacement the controller resets the belief, reobserves and
rematches before executing any second stroke. An unlocked row may
still contain unknown cells. \hfill$\square$

\subsection{Execution under delayed and lost messages}
\noindent\textbf{Proposition 5 (Epoch safety and direct repair).}
Commands travel over channels with arbitrary finite delays
$\Delta_{ii'}(t_{\mathrm{send}})\ge0$ and packet loss probability
$p_{\mathrm{drop}}\in[0,1)$, where $i,i'$ index network endpoints
and $t_{\mathrm{send}}$ is the send time. The admission invariant holds on each trace. It requires
no independence or fairness of delivery. At each bay use a
non-reused integer physical epoch $e_m\ge0$. Increment it for each registered displacement and each
new target, invalidating old certificates. Synchronize all such changes, including arrivals, with
the local service lock. Each command carries its issuing epoch
$e_{\mathrm{cmd}}$, bay, target and requested skill. For a push or grasp, one
atomic local transition checks the epoch, verifies the current
service stage, acquires exclusive service if idle and starts execution. A clearing start requires local clearing
authorization and a grasp start requires local grasp authorization.
A waiting handoff requires a fresh authorization to issue a new
command for a later epoch.

\emph{Proof.} Order the bay's atomic transitions by their
linearization points. Message delivery can change a robot's mirror
or intent. The only transitions that start physical service require
$e_{\mathrm{cmd}}=e_m$ at that same point. A preceding registered
change has already incremented $e_m$. A subsequent change cannot
precede this start in the local order. Thus
\begin{equation}
 N_{\mathrm{stale}}=\sum_{\text{physical Clear/Grasp starts}}
           \mathbf1\{e_{\mathrm{cmd}}\ne e_m\}=0
 \label{eq:c2-lease}
\end{equation}
where $N_{\mathrm{stale}}$ counts stale starts on any trace, with
epochs evaluated at execution start. Arbitrarily delayed, duplicated,
reordered or absent messages preserve this invariant. Current
certificates may themselves be erroneous. Service completion,
physical collision freedom and throughput are separate outcomes.

At a single arriving belief update define the direct opportunistic
repair frontier by
\begin{equation}
 \mathcal R_{\mathrm{dir}}(m)\subseteq
 \{i\in\mathcal N_{\mathrm r}(m): i\text{ en route},\
                      \Delta U_i(m)>\tau_{\mathrm{rep}}\},
 \label{eq:c2-frontier}
\end{equation}
where $\mathcal N_{\mathrm r}(m)$ is the bay's designated set of directly
coupled robots, $\Delta U_i(m)$
is the proposed raw score minus $(1.2 k_{\mathrm{old}}-t_{\mathrm{old}})$
with the old skill index and remaining travel time. The reference omits slack,
skill cost and retention bonus. Select the three robots whose home depots are nearest
to the bay by Manhattan distance, breaking ties by $(i-m)\bmod N$.
Robots may share a depot.
Here
$\tau_{\mathrm{rep}}\ge0$ is the hysteresis threshold, and
$\mathcal R_{\mathrm{dir}}(m)$ contains robots directly revising a
valid en-route commitment for this opportunity. This inclusion follows
from the policy guard, including strict rejection at equality. Hence
$|\mathcal R_{\mathrm{dir}}(m)|\le|\mathcal N_{\mathrm r}(m)|\le\kappa_{\max}$,
where $\kappa_{\max}$ is the configured neighborhood cap. A
lease expiration, invalidation or task completion can require a
different repair. A direct revision may broadcast an intention that
changes another robot's local assignment. Along a chain of such
messages, distinct recipients outside the original set can revise.
Thus a cap of three bounds direct eligibility while a source update's
cumulative fraction of a fleet of $N$ robots can exceed $3/N$.
\hfill$\square$
```

The [simulator](../code/fleet_async/fleet_core/radio.py) checks the requested stage for an observation. The version invariant applies to a push or grasp. The bay advances its version at target activation or when a clearing action moves a body centre by more than 0.1 mm. A primary push or grasp must still have its issued version. A matching follow-on reservation can receive a new local instruction for the current version at arrival. Unregistered movement and measurement error remain possible.

### Archived evidence and scope

| Result | Observation in the shelf simulator |
| --- | --- |
| Conditional crossing bound | The eligible clear-path trials are too sparse to establish the conditional null empirically. |
| Registration and rejection | [Reversing the signed error](../supplementary/reflection_counts.csv) changes access in 191 of 998 tests below 6 mm. These are hypothetical positions relative to the same reference. The first accepted estimate can precede the lock used in the bound. |
| Frozen coverage | The price probe uses 301 fixed development beliefs. The intersection of all three maximizing sets is nonempty at each, with multiple views in 300 cases. This statement concerns the stored channels after ordered projection. A different observation stream changes the problem. |
| Two-step removal | The physical simulator displaces obstacles. It tests the planner separately from the idealized removal result. |
| Serialized admission | Version checks exclude obsolete clear or grasp starts in the model. The observed all-cause contact counts remain positive. |

### References for the derivations

```latex
\begin{thebibliography}{2}
\bibitem{c2howard}
S.~R. Howard, A. Ramdas, J. McAuliffe, and J. Sekhon,
\textit{Time-uniform Chernoff bounds via nonnegative supermartingales},
Probability Surveys, vol.~17, pp.~257--317, 2020,
doi: 10.1214/18-PS321.
\bibitem{c2nemhauser}
G.~L. Nemhauser, L.~A. Wolsey, and M.~L. Fisher,
\textit{An analysis of approximations for maximizing submodular set functions---I},
Mathematical Programming, vol.~14, pp.~265--294, 1978,
doi: 10.1007/BF01588971.
\end{thebibliography}
```

Ville's maximal inequality is Lemma 1 in Howard et al. The finite-budget greedy factor is the cardinality-constrained result of Nemhauser et al. [Howard et al.](https://doi.org/10.1214/18-PS321) · [Nemhauser et al.](https://doi.org/10.1007/BF01588971)

### Reproducing the finite checks

From this directory, run `python -B verify_theory.py` in an environment with NumPy and SymPy. The script writes the seeds, case counts, exact crossing probabilities, stress-trace counters, dependency versions, and proof and verifier digests to `theory_verification_report.json`. The finite models test the identities and decision rules. Sensor calibration, physical removal success and network throughput require separate measurements.
