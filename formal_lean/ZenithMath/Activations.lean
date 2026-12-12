import ZenithMath.OrderedField

/-!
# ZenithMath.Activations

Formal verification of `zenith_core/layers/activations.py` and genetic AST invariants
(`zenith_core/experimental/generators/genetic_generator.py`):

1. Proof of the original `safe_div` singularity bug (`y = -eps => y + eps = 0`).
2. Proof that fixed `safe_div` has strictly non-zero denominator `|denom(y)| >= eps > 0`
   for ALL `y` and obeys `|safe_div(x, y, eps)| <= |x| / eps`.
3. Proof that `Charbonnier(x, eps) = sqrt(x^2 + eps^2)` is strictly positive (`>= eps`),
   even (`f(-x) = f(x)`), satisfies `|x| <= f(x) <= |x| + eps`, and has derivative
   strictly bounded by `|f'(x)| < 1` (1-Lipschitz, no exploding gradient).
4. Proof that `SafeExp` input clamping always lands in `[lo, hi]`.
5. Proof of structural totality and depth-bounding for `GeneExpr.prune`.
-/

namespace ZenithMath.Activations

open ZenithMath

section SafeDiv

variable {F : Type} [OrderedField F]

/-- Original buggy denominator in `genetic_generator.py`: `y + eps`. -/
def oldSafeDivDenom (y eps : F) : F := y + eps

/-- Formal counterexample proving the original `safe_div` divides by zero at `y = -eps`. -/
theorem old_safe_div_singularity (eps : F) : oldSafeDivDenom (-eps) eps = 0 :=
  neg_add eps

/-- Fixed denominator in `zenith_core/layers/activations.py`:
    `y + eps` if `y >= 0`, else `y - eps`. -/
def safeDivDenom (y eps : F) : F :=
  if 0 ≤ y then y + eps else y - eps

/-- Fixed safe division. -/
def safeDiv (x y eps : F) : F :=
  x / safeDivDenom y eps

/-- Sign preservation: `denom(y) >= eps > 0` for `y >= 0`, and `denom(y) <= -eps < 0` for `y < 0`. -/
theorem safe_div_denom_pos_of_nonneg {y eps : F} (hy : 0 ≤ y) (heps : 0 < eps) :
    eps ≤ safeDivDenom y eps ∧ 0 < safeDivDenom y eps := by
  unfold safeDivDenom
  simp only [hy, ↓reduceIte]
  have hge : eps ≤ y + eps := by
    have h1 := add_le_add_right hy eps
    rw [OrderedField.zero_add] at h1
    exact h1
  exact ⟨hge, lt_of_lt_of_le heps hge⟩

theorem safe_div_denom_neg_of_neg {y eps : F} (hy : ¬ (0 ≤ y)) (heps : 0 < eps) :
    safeDivDenom y eps ≤ -eps ∧ safeDivDenom y eps < 0 := by
  unfold safeDivDenom
  simp only [hy, ↓reduceIte]
  have hylt : y < 0 := lt_of_not_le hy
  have hle : y - eps ≤ -eps := by
    have h1 := add_le_add_right (le_of_lt hylt) (-eps)
    rw [OrderedField.zero_add] at h1
    exact h1
  have hnegeps : -eps < 0 := by
    have h1 := neg_le_neg (le_of_lt heps)
    rw [neg_zero] at h1
    apply lt_of_le_of_ne h1
    intro heq
    have : eps = 0 := by
      have := congrArg (-·) heq
      rw [neg_neg, neg_zero] at this
      exact this
    exact ne_of_gt heps this
  exact ⟨hle, lt_of_le_of_lt hle hnegeps⟩

/-- Main safety theorem: for ALL `y : F`, `|safeDivDenom y eps| >= eps > 0`. -/
theorem safe_div_denom_abs_ge {y eps : F} (heps : 0 < eps) :
    eps ≤ absF (safeDivDenom y eps) := by
  by_cases hy : 0 ≤ y
  · have ⟨hge, hpos⟩ := safe_div_denom_pos_of_nonneg hy heps
    rw [absF_of_nonneg (le_of_lt hpos)]
    exact hge
  · have ⟨hle, hneg⟩ := safe_div_denom_neg_of_neg hy heps
    rw [absF_of_neg hneg]
    have h1 := neg_le_neg hle
    rw [neg_neg] at h1
    exact h1

/-- Corollary: `safeDivDenom y eps ≠ 0` for ALL `y : F` whenever `eps > 0`. -/
theorem safe_div_denom_ne_zero {y eps : F} (heps : 0 < eps) :
    safeDivDenom y eps ≠ 0 := by
  intro heq
  have hge := safe_div_denom_abs_ge (y := y) heps
  rw [heq, absF_of_nonneg (OrderedField.le_refl 0)] at hge
  exact (not_le_of_lt heps) hge

/-- Output magnitude bound: `|safeDiv x y eps| <= |x| / eps` for ALL `x, y`. -/
theorem safe_div_abs_bound {x y eps : F} (heps : 0 < eps) :
    absF (safeDiv x y eps) ≤ absF x / eps := by
  unfold safeDiv
  rw [absF_div (safe_div_denom_ne_zero heps)]
  exact div_le_div_of_le_left (absF_nonneg x) heps (safe_div_denom_abs_ge heps)

end SafeDiv

section Charbonnier

variable {F : Type} [SqrtOrderedField F]

/-- Charbonnier / SRAU activation: `sqrt(x^2 + eps^2)`. -/
def charbonnier (x eps : F) : F :=
  SqrtOrderedField.sqrt (x * x + eps * eps)

/-- Analytic derivative of Charbonnier: `x / sqrt(x^2 + eps^2)`. -/
def charbonnierDeriv (x eps : F) : F :=
  x / charbonnier x eps

theorem sum_sq_nonneg (x eps : F) : 0 ≤ x * x + eps * eps := by
  have h := add_le_add (sq_nonneg x) (sq_nonneg eps)
  rw [OrderedField.zero_add] at h
  exact h

/-- `Charbonnier(x, eps) >= eps > 0` for ALL `x`. -/
theorem charbonnier_ge_eps {x eps : F} (heps : 0 < eps) :
    eps ≤ charbonnier x eps ∧ 0 < charbonnier x eps := by
  unfold charbonnier
  have h1 : eps * eps ≤ x * x + eps * eps := by
    have h := add_le_add_right (sq_nonneg x) (eps * eps)
    rw [OrderedField.zero_add] at h
    exact h
  have h2 := sqrt_mono (sq_nonneg eps) h1
  rw [sqrt_sq_eq_abs, absF_of_nonneg (le_of_lt heps)] at h2
  exact ⟨h2, lt_of_lt_of_le heps h2⟩

/-- Even symmetry: `Charbonnier(-x, eps) = Charbonnier(x, eps)`. -/
theorem charbonnier_even (x eps : F) : charbonnier (-x) eps = charbonnier x eps := by
  unfold charbonnier
  rw [neg_mul_neg]

/-- Lower bound: `|x| <= Charbonnier(x, eps)` (strictly `<` when `eps > 0`). -/
theorem abs_lt_charbonnier {x eps : F} (heps : 0 < eps) :
    absF x < charbonnier x eps := by
  unfold charbonnier
  have heps2 : 0 < eps * eps := mul_pos heps heps
  have hlt : x * x < x * x + eps * eps := by
    have h := add_lt_add_left heps2 (x * x)
    rw [add_zero] at h
    exact h
  have h2 := sqrt_strict_mono (sq_nonneg x) hlt
  rw [sqrt_sq_eq_abs] at h2
  exact h2

/-- Upper bound: `Charbonnier(x, eps) <= |x| + eps` (approximation error to `|x|` is at most `eps`). -/
theorem charbonnier_le_abs_add_eps {x eps : F} (heps : 0 < eps) :
    charbonnier x eps ≤ absF x + eps := by
  unfold charbonnier
  have hnn : 0 ≤ absF x + eps := by
    have h := add_le_add (absF_nonneg x) (le_of_lt heps)
    rw [OrderedField.zero_add] at h
    exact h
  apply le_of_sq_le_sq (SqrtOrderedField.sqrt_nonneg (sum_sq_nonneg x eps)) hnn
  rw [SqrtOrderedField.sqrt_sq (sum_sq_nonneg x eps)]
  have hexpand : (absF x + eps) * (absF x + eps) =
      (x * x + eps * eps) + (absF x * eps + eps * absF x) := by
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib, absF_sq]
    rw [OrderedField.add_assoc (x * x), ← OrderedField.add_assoc (absF x * eps) (eps * absF x),
        OrderedField.add_comm (absF x * eps + eps * absF x) (eps * eps),
        ← OrderedField.add_assoc (x * x)]
  rw [hexpand]
  have hcross : 0 ≤ absF x * eps + eps * absF x := by
    have h1 := OrderedField.mul_nonneg (absF_nonneg x) (le_of_lt heps)
    have h2 := OrderedField.mul_nonneg (le_of_lt heps) (absF_nonneg x)
    have h3 := add_le_add h1 h2
    rw [OrderedField.zero_add] at h3
    exact h3
  have h4 := OrderedField.add_le_add_left hcross (x * x + eps * eps)
  rw [add_zero] at h4
  exact h4

/-- Lipschitz / gradient-health theorem: `|Charbonnier'(x, eps)| < 1` everywhere! -/
theorem charbonnier_deriv_abs_lt_one {x eps : F} (heps : 0 < eps) :
    absF (charbonnierDeriv x eps) < 1 := by
  unfold charbonnierDeriv
  have ⟨_, hpos⟩ := charbonnier_ge_eps (x := x) heps
  rw [absF_div (ne_of_gt hpos), absF_of_nonneg (le_of_lt hpos)]
  exact div_lt_one_of_lt (abs_lt_charbonnier heps) hpos

end Charbonnier

section SafeExpClamp

variable {F : Type} [OrderedField F]

/-- `SafeExp` input clamp guarantees the exponent stays inside `[minVal, maxVal]`. -/
theorem safe_exp_arg_bounded {x minVal maxVal : F} (h : minVal ≤ maxVal) :
    minVal ≤ clampF x minVal maxVal ∧ clampF x minVal maxVal ≤ maxVal :=
  clampF_bounds h

end SafeExpClamp

section GeneticAST

/-- Symbolic expression tree mirroring `GeneNode` in `genetic_generator.py`. -/
inductive GeneExpr where
  | varX : GeneExpr
  | constVal : Int → GeneExpr
  | unary : String → GeneExpr → GeneExpr
  | binary : String → GeneExpr → GeneExpr → GeneExpr
  deriving Repr, DecidableEq

def GeneExpr.depth : GeneExpr → Nat
  | .varX => 1
  | .constVal _ => 1
  | .unary _ a => 1 + a.depth
  | .binary _ a b => 1 + max a.depth b.depth

def GeneExpr.countNodes : GeneExpr → Nat
  | .varX => 1
  | .constVal _ => 1
  | .unary _ a => 1 + a.countNodes
  | .binary _ a b => 1 + a.countNodes + b.countNodes

/-- Mirrors `GeneNode.prune_to_depth` in `genetic_generator.py`. -/
def GeneExpr.prune : GeneExpr → Nat → GeneExpr
  | .varX, _ => .varX
  | .constVal c, _ => .constVal c
  | .unary op a, d => if d ≤ 1 then .varX else .unary op (a.prune (d - 1))
  | .binary op a b, d => if d ≤ 1 then .varX else .binary op (a.prune (d - 1)) (b.prune (d - 1))

theorem gene_countNodes_pos (e : GeneExpr) : 1 ≤ e.countNodes := by
  cases e <;> simp [GeneExpr.countNodes] <;> omega

theorem gene_depth_le_countNodes (e : GeneExpr) : e.depth ≤ e.countNodes := by
  induction e with
  | varX => simp [GeneExpr.depth, GeneExpr.countNodes]
  | constVal _ => simp [GeneExpr.depth, GeneExpr.countNodes]
  | unary _ a iha => simp [GeneExpr.depth, GeneExpr.countNodes]; omega
  | binary _ a b iha ihb =>
    simp [GeneExpr.depth, GeneExpr.countNodes]
    have ha := gene_countNodes_pos a
    have hb := gene_countNodes_pos b
    omega

/-- Proof that `GeneExpr.prune` ALWAYS bounds tree depth by `max 1 d`. -/
theorem gene_prune_respects_depth (e : GeneExpr) (d : Nat) :
    (e.prune d).depth ≤ max 1 d := by
  induction e generalizing d with
  | varX => simp [GeneExpr.prune, GeneExpr.depth]; omega
  | constVal _ => simp [GeneExpr.prune, GeneExpr.depth]; omega
  | unary _ a iha =>
    unfold GeneExpr.prune
    split
    · simp [GeneExpr.depth]; omega
    · rename_i h
      simp only [GeneExpr.depth]
      have ih := iha (d - 1)
      omega
  | binary _ a b iha ihb =>
    unfold GeneExpr.prune
    split
    · simp [GeneExpr.depth]; omega
    · rename_i h
      simp only [GeneExpr.depth]
      have ih1 := iha (d - 1)
      have ih2 := ihb (d - 1)
      omega

end GeneticAST

end ZenithMath.Activations
