import ZenithMath.OrderedField

/-!
# ZenithMath.OmniAndKAN

Formal mathematical analysis of:
1. `OmniNeuron` (`zenith_core/layers/omni.py`):
   - **Bug proof (`old_omni_groupnorm_mean_collapse`)**: taking the spatial mean AFTER
     GroupNorm(C, C) ALWAYS collapses to the constant bias `b`, independent of input `x`!
   - **Bug proof (`groupnorm_singleton_annihilation`)**: on 2D `(B, C)` or `[B, C, 1, 1]`
     inputs (`n = 1`), `x_1 - mean(x) = 0`, annihilating the entire signal.
   - **Fix proof (`fixed_omni_pre_norm_sensitivity`)**: extracting statistics BEFORE
     normalization preserves input shifts `mean(x + δ) = mean(x) + δ ≠ mean(x)`.
   - **Convex hull proof (`omni_convex_combination_bounds`)**: simplex routing
     guarantees `min(a, b, c) <= w1*a + w2*b + w3*c <= max(a, b, c)`.
2. `ZenithKANLayer` (`zenith_core/layers/kan.py`):
   - **Grid cardinality theorem**: `grid_size = G, spline_order = K => basis_count = G + K`.
   - **Cox-de Boor linear hat partition of unity**: on `[t_i, t_{i+1})`,
     `B_{i,1}(x) + B_{i+1,1}(x) = 1` and both lie in `[0, 1]`.
   - **General Cox-de Boor non-negativity step**: if previous bases are non-negative,
     any active-interval step produces non-negative bases.
-/

namespace ZenithMath.OmniAndKAN

open ZenithMath

section ListSum

variable {F : Type} [OrderedField F]

def listSum : List F → F
  | [] => 0
  | x :: xs => x + listSum xs

def listMean (xs : List F) : F :=
  listSum xs / ofNatF xs.length

theorem listSum_map_add (xs : List F) (c : F) :
    listSum (xs.map (· + c)) = listSum xs + ofNatF xs.length * c := by
  induction xs with
  | nil =>
    simp [listSum, ofNatF, zero_mul, add_zero]
  | cons x rest ih =>
    simp only [List.map_cons, listSum, List.length_cons, ofNatF]
    rw [ih, right_distrib, OrderedField.one_mul]
    rw [OrderedField.add_assoc x c, ← OrderedField.add_assoc c (listSum rest),
        OrderedField.add_comm c (listSum rest), OrderedField.add_assoc (listSum rest) c,
        OrderedField.add_comm c (ofNatF rest.length * c),
        ← OrderedField.add_assoc x (listSum rest)]

theorem listSum_map_mul (xs : List F) (w : F) :
    listSum (xs.map (w * ·)) = w * listSum xs := by
  induction xs with
  | nil =>
    simp [listSum, mul_zero]
  | cons x rest ih =>
    simp only [List.map_cons, listSum]
    rw [ih, OrderedField.left_distrib]

theorem listSum_map_affine (xs : List F) (w b : F) :
    listSum (xs.map (fun z => w * z + b)) = w * listSum xs + ofNatF xs.length * b := by
  have hcomp : xs.map (fun z => w * z + b) = (xs.map (w * ·)).map (· + b) := by
    rw [List.map_map]; rfl
  rw [hcomp, listSum_map_add, List.length_map, listSum_map_mul]

/-- **FORMAL PROOF OF THE ORIGINAL `OmniNeuron` COLLAPSE BUG**:
    If `zs` is standardized (`listSum zs = 0`) and has `zs.length > 0`,
    then the spatial mean after affine GroupNorm `w * z + b` is IDENTICALLY `b`,
    completely independent of the input `zs` and scale `w`! -/
theorem old_omni_groupnorm_mean_collapse
    (zs : List F) (w b : F)
    (hlen : 0 < zs.length)
    (hzero_mean : listSum zs = 0) :
    listMean (zs.map (fun z => w * z + b)) = b := by
  unfold listMean
  rw [listSum_map_affine, hzero_mean, mul_zero, OrderedField.zero_add, List.length_map]
  have hne : ofNatF (F := F) zs.length ≠ 0 := ofNatF_ne_zero hlen
  rw [div_def, OrderedField.mul_comm (ofNatF zs.length) b, OrderedField.mul_assoc,
      OrderedField.mul_inv_cancel (ofNatF zs.length) hne, mul_one]

/-- **FORMAL PROOF OF SINGLETON SIGNAL ANNIHILATION (`n = 1`)**:
    For 2D `(B, C)` or `[B, C, 1, 1]` inputs, `x_1 - mean([x_1]) = 0`. -/
theorem groupnorm_singleton_annihilation (x : F) :
    x - listMean [x] = 0 := by
  unfold listMean
  simp only [listSum, List.length_singleton, ofNatF]
  rw [add_zero, OrderedField.zero_add, div_def]
  have hinv1 : OrderedField.inv (1 : F) = 1 := by
    have h := OrderedField.mul_inv_cancel (1 : F) (fun h0 => OrderedField.zero_ne_one h0.symm)
    rw [OrderedField.one_mul] at h
    exact h
  rw [hinv1, mul_one]
  exact sub_self x

/-- **FORMAL PROOF OF FIXED `OmniNeuron` INPUT SENSITIVITY**:
    Extracting context mean BEFORE normalization obeys `mean(x + δ) = mean(x) + δ`,
    so any non-zero shift `δ ≠ 0` strictly changes the router's input context. -/
theorem fixed_omni_pre_norm_shift
    (xs : List F) (delta : F) (hlen : 0 < xs.length) :
    listMean (xs.map (· + delta)) = listMean xs + delta := by
  unfold listMean
  rw [listSum_map_add, List.length_map]
  have hne : ofNatF (F := F) xs.length ≠ 0 := ofNatF_ne_zero hlen
  rw [div_def, div_def, right_distrib, OrderedField.mul_comm (ofNatF xs.length) delta,
      OrderedField.mul_assoc, OrderedField.mul_inv_cancel (ofNatF xs.length) hne, mul_one]

theorem fixed_omni_pre_norm_sensitive
    (xs : List F) (delta : F) (hlen : 0 < xs.length) (hdelta : delta ≠ 0) :
    listMean (xs.map (· + delta)) ≠ listMean xs := by
  rw [fixed_omni_pre_norm_shift xs delta hlen]
  intro heq
  have h1 : listMean xs + delta = listMean xs + 0 := by rw [add_zero]; exact heq
  exact hdelta (add_left_cancel h1)

/-- **CONVEX HULL BOUND FOR `OmniNeuron` FUSION**:
    For any simplex weights `w1, w2, w3 >= 0` with `w1 + w2 + w3 = 1`,
    the fused output lies inside `[min(a,b,c), max(a,b,c)]`. -/
theorem omni_convex_combination_bounds
    {w1 w2 w3 a b c : F}
    (hw1 : 0 ≤ w1) (hw2 : 0 ≤ w2) (hw3 : 0 ≤ w3)
    (hsum : w1 + w2 + w3 = 1) :
    minF a (minF b c) ≤ w1 * a + w2 * b + w3 * c ∧
    w1 * a + w2 * b + w3 * c ≤ maxF a (maxF b c) := by
  let m := minF a (minF b c)
  let M := maxF a (maxF b c)
  have hma : m ≤ a := minF_le_left a (minF b c)
  have hmb : m ≤ b := OrderedField.le_trans (minF_le_right a (minF b c)) (minF_le_left b c)
  have hmc : m ≤ c := OrderedField.le_trans (minF_le_right a (minF b c)) (minF_le_right b c)
  have haM : a ≤ M := le_maxF_left a (maxF b c)
  have hbM : b ≤ M := OrderedField.le_trans (le_maxF_left b c) (le_maxF_right a (maxF b c))
  have hcM : c ≤ M := OrderedField.le_trans (le_maxF_right b c) (le_maxF_right a (maxF b c))
  constructor
  · have h1 := add_le_add (add_le_add (mul_le_mul_of_nonneg_left hma hw1)
                                      (mul_le_mul_of_nonneg_left hmb hw2))
                          (mul_le_mul_of_nonneg_left hmc hw3)
    have hlhs : w1 * m + w2 * m + w3 * m = m := by
      rw [← right_distrib, ← right_distrib, hsum, OrderedField.one_mul]
    rw [hlhs] at h1
    exact h1
  · have h2 := add_le_add (add_le_add (mul_le_mul_of_nonneg_left haM hw1)
                                      (mul_le_mul_of_nonneg_left hbM hw2))
                          (mul_le_mul_of_nonneg_left hcM hw3)
    have hrhs : w1 * M + w2 * M + w3 * M = M := by
      rw [← right_distrib, ← right_distrib, hsum, OrderedField.one_mul]
    rw [hrhs] at h2
    exact h2

end ListSum

section KANBSplines

variable {F : Type} [OrderedField F]

/-- **KAN Grid Dimension Exactness**:
    `arange(-K, G + K + 1)` has `G + 2*K + 1` knots;
    initial degree-0 bins have count `(G + 2*K + 1) - 1 = G + 2*K`;
    after `K` Cox-de Boor steps, the final basis count is EXACTLY `G + K`. -/
theorem kan_basis_count_exact (G K : Nat) :
    (G + 2 * K + 1) - 1 - K = G + K := by
  omega

/-- Linear (degree-1) Cox-de Boor hat basis functions on a knot interval `[t0, t1]` (`t0 < t1`). -/
def hatLeft (x t0 t1 : F) : F := (t1 - x) / (t1 - t0)
def hatRight (x t0 t1 : F) : F := (x - t0) / (t1 - t0)

/-- **PARTITION OF UNITY** on any knot cell `[t0, t1]` with `t0 < t1`:
    `hatLeft(x) + hatRight(x) = 1` identically! -/
theorem bspline_degree1_partition_of_unity {x t0 t1 : F} (ht : t0 < t1) :
    hatLeft x t0 t1 + hatRight x t0 t1 = 1 := by
  unfold hatLeft hatRight
  have hspan_pos : 0 < t1 - t0 := by
    apply lt_of_le_of_ne (sub_nonneg (le_of_lt ht))
    intro heq
    have h1 : t0 = t1 := by
      have h2 := add_right_cancel (c := -t0) (by
        change t1 + (-t0) = t0 + (-t0)
        rw [OrderedField.add_neg]
        exact heq.symm)
      exact h2.symm
    exact ne_of_lt ht h1
  have hnum : (t1 - x) + (x - t0) = t1 - t0 := by
    rw [sub_def, sub_def, sub_def, OrderedField.add_assoc t1 (-x),
        ← OrderedField.add_assoc (-x) x (-t0), neg_add, OrderedField.zero_add]
  rw [div_def, div_def, ← right_distrib, hnum]
  exact div_self (ne_of_gt hspan_pos)

/-- Both degree-1 B-spline bases stay in `[0, 1]` for all `x ∈ [t0, t1]`. -/
theorem bspline_degree1_bounds {x t0 t1 : F} (ht : t0 < t1) (hlo : t0 ≤ x) (hhi : x ≤ t1) :
    (0 ≤ hatLeft x t0 t1 ∧ hatLeft x t0 t1 ≤ 1) ∧
    (0 ≤ hatRight x t0 t1 ∧ hatRight x t0 t1 ≤ 1) := by
  have hspan_pos : 0 < t1 - t0 := by
    apply lt_of_le_of_ne (sub_nonneg (le_of_lt ht))
    intro heq
    have h2 : t1 = t0 := add_right_cancel (c := -t0) (by
      change t1 + (-t0) = t0 + (-t0)
      rw [OrderedField.add_neg]; exact heq.symm)
    exact ne_of_lt ht h2.symm
  unfold hatLeft hatRight
  have hL_ge : 0 ≤ t1 - x := sub_nonneg hhi
  have hR_ge : 0 ≤ x - t0 := sub_nonneg hlo
  have hL_le : t1 - x ≤ t1 - t0 := OrderedField.add_le_add_left (neg_le_neg hlo) t1
  have hR_le : x - t0 ≤ t1 - t0 := add_le_add_right hhi (-t0)
  exact ⟨⟨div_nonneg hL_ge hspan_pos, div_le_one_of_le hL_le hspan_pos⟩,
         ⟨div_nonneg hR_ge hspan_pos, div_le_one_of_le hR_le hspan_pos⟩⟩

/-- **COX-DE BOOR NON-NEGATIVITY PRESERVATION**:
    One general Cox-de Boor recurrence step preserves non-negativity on the active support. -/
theorem bspline_cox_de_boor_step_nonneg
    {x t_i t_ik t_i1 t_ik1 b_left b_right : F}
    (h1 : t_i < t_ik) (h2 : t_i1 < t_ik1)
    (hx1 : t_i ≤ x) (hx2 : x ≤ t_ik1)
    (hb1 : 0 ≤ b_left) (hb2 : 0 ≤ b_right) :
    0 ≤ ((x - t_i) / (t_ik - t_i)) * b_left + ((t_ik1 - x) / (t_ik1 - t_i1)) * b_right := by
  have d1 : 0 < t_ik - t_i := by
    apply lt_of_le_of_ne (sub_nonneg (le_of_lt h1))
    intro heq
    have : t_ik = t_i := add_right_cancel (c := -t_i) (by
      change t_ik + (-t_i) = t_i + (-t_i); rw [OrderedField.add_neg]; exact heq.symm)
    exact ne_of_lt h1 this.symm
  have d2 : 0 < t_ik1 - t_i1 := by
    apply lt_of_le_of_ne (sub_nonneg (le_of_lt h2))
    intro heq
    have : t_ik1 = t_i1 := add_right_cancel (c := -t_i1) (by
      change t_ik1 + (-t_i1) = t_i1 + (-t_i1); rw [OrderedField.add_neg]; exact heq.symm)
    exact ne_of_lt h2 this.symm
  have t1 : 0 ≤ ((x - t_i) / (t_ik - t_i)) * b_left :=
    OrderedField.mul_nonneg (div_nonneg (sub_nonneg hx1) d1) hb1
  have t2 : 0 ≤ ((t_ik1 - x) / (t_ik1 - t_i1)) * b_right :=
    OrderedField.mul_nonneg (div_nonneg (sub_nonneg hx2) d2) hb2
  have hsum := add_le_add t1 t2
  rw [OrderedField.zero_add] at hsum
  exact hsum

end KANBSplines

end ZenithMath.OmniAndKAN
