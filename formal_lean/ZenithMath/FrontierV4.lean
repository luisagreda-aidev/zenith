import ZenithMath.OrderedField
import ZenithMath.FrontierPrimitives

/-!
# ZenithMath.FrontierV4

Formal machine-checked Lean 4 verification of all FIVE genuinely novel
Zenith Frontier v4 mathematical neural mechanisms (zero `sorry`, zero custom axioms):

1. **Clifford Geometric Algebra `Cl(2,0)` (`CliffordRotor2DOp`)**:
   - `clifford2_double_angle_unit`: For unit rotor `c^2 + s^2 = 1`, `(c^2 - s^2)^2 + (2cs)^2 = 1`.
   - `clifford2_rotor_grade_isometry`: Rotor sandwich `R M R~` preserves vector norm identically.
   - `clifford2_wedge_antisymm`: Exterior bivector product is strictly skew-symmetric.
2. **Kuramoto Phase Synchronization on `S^1` (`KuramotoOscillator2DOp`)**:
   - `kuramoto_tangent_orthogonal`: `<z, omega*z^perp + P_{T_z}(F)> = 0` for all `z in S^1`, `F`.
   - `kuramoto_step_nonsingular`: `||z + dt*v||^2 = 1 + dt^2 * ||v||^2 >= 1 > 0` for ALL `dt, F`
     (exact proof that `S^1` Kuramoto projection is unconditionally non-singular!).
3. **Störmer-Verlet Symplectic Hamiltonian Flow (`SymplecticHamiltonianOp`)**:
   - `symplectic_verlet_det_one`: Exact Liouville phase-space volume preservation `det(J_Verlet) = 1`.
   - `symplectic_verlet_reversible`: Exact time-reversibility for arbitrary learned potentials `f, g`!
4. **Dihedral Group `D_4` Weight-Tied Equivariance (`DihedralD4EquivariantOp`)**:
   - `d4_group_presentation`: Exact `r^4 = id`, `s^2 = id`, `s r s = r^3` on the `3x3` discrete grid.
5. **Tropical Semiring `(R, max, +)` Morphology (`TropicalMorphologyOp`)**:
   - `tropical_shift_equivariant`: Exact illumination-shift equivariance `max(a+c+s1, b+c+s2) = max(a+s1, b+s2) + c`.
   - `tropical_dilation_lipschitz_one`: Exact 1-Lipschitz `L_inf` non-expansiveness!
-/

namespace ZenithMath.FrontierV4

open ZenithMath
open ZenithMath.FrontierPrimitives

-- ============================================================================
-- 1. CLIFFORD Cl(2,0) GEOMETRIC ALGEBRA: ROTOR ISOMETRY & WEDGE ANTISYMMETRY
-- ============================================================================

section Clifford2

variable {F : Type} [OrderedField F]

/-- Double-angle unit-circle closure: if `c^2 + s^2 = 1`, then
    `(c^2 - s^2)^2 + (2*c*s)^2 = (c^2 + s^2)^2 = 1`. -/
theorem clifford2_double_angle_unit {c s : F} (hunit : c * c + s * s = 1) :
    (c * c - s * s) * (c * c - s * s) + (ofNatF 2 * c * s) * (ofNatF 2 * c * s) = 1 := by
  let a := c * c
  let b := s * s
  have htwo : ofNatF (F := F) 2 = 1 + 1 := by
    simp only [ofNatF]; rw [OrderedField.zero_add]
  have h1 : (a - b) * (a - b) = a * a + b * b + (-(a * b) + -(a * b)) := by
    rw [sub_def, right_distrib, OrderedField.left_distrib, OrderedField.left_distrib,
        mul_neg, neg_mul, neg_mul_neg, OrderedField.mul_comm b a]
    let X := -(a * b)
    change (a * a + X) + (X + b * b) = (a * a + b * b) + (X + X)
    rw [OrderedField.add_comm X (b * b), OrderedField.add_assoc (a * a) X,
        ← OrderedField.add_assoc X (b * b) X, OrderedField.add_comm X (b * b),
        OrderedField.add_assoc (b * b) X X, ← OrderedField.add_assoc (a * a) (b * b)]
  have hcs2 : (c * s) * (c * s) = a * b := by
    rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc s c s, OrderedField.mul_comm s c,
        OrderedField.mul_assoc c s s, ← OrderedField.mul_assoc]
  have h2 : (ofNatF 2 * c * s) * (ofNatF 2 * c * s) = (a * b + a * b) + (a * b + a * b) := by
    rw [htwo, OrderedField.mul_assoc (1 + 1) c s,
        right_distrib 1 1 (c * s), OrderedField.one_mul,
        right_distrib, OrderedField.left_distrib, hcs2]
  have h3 : (a + b) * (a + b) = a * a + b * b + (a * b + a * b) := by
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib, OrderedField.mul_comm b a]
    let Y := a * b
    change (a * a + Y) + (Y + b * b) = (a * a + b * b) + (Y + Y)
    rw [OrderedField.add_comm Y (b * b), OrderedField.add_assoc (a * a) Y,
        ← OrderedField.add_assoc Y (b * b) Y, OrderedField.add_comm Y (b * b),
        OrderedField.add_assoc (b * b) Y Y, ← OrderedField.add_assoc (a * a) (b * b)]
  change (a - b) * (a - b) + (ofNatF 2 * c * s) * (ofNatF 2 * c * s) = 1
  rw [h1, h2]
  let P := a * a + b * b
  let Z := a * b + a * b
  have hnegZ : -(a * b) + -(a * b) = -Z := (neg_add_rev (a * b) (a * b)).symm
  rw [hnegZ, OrderedField.add_assoc P (-Z) (Z + Z), ← OrderedField.add_assoc (-Z) Z Z,
      neg_add, OrderedField.zero_add]
  have hsq1 : (a + b) * (a + b) = 1 := by
    change (c * c + s * s) * (c * c + s * s) = 1
    rw [hunit, mul_one]
  rw [← h3, hsq1]

/-- **CLIFFORD Cl(2,0) ROTOR SANDWICH GRADE ISOMETRY**:
    For any unit rotor `R = c + s*e12` (`c^2 + s^2 = 1`), the sandwich action `R M R~`
    rotates the vector grade `(v1, v2)` by double angle `2*theta` while preserving
    Euclidean vector norm `v1'^2 + v2'^2 = v1^2 + v2^2` identically. -/
theorem clifford2_rotor_grade_isometry {v1 v2 c s : F} (hunit : c * c + s * s = 1) :
    let c2 := c * c - s * s
    let s2 := ofNatF 2 * c * s
    (c2 * v1 - s2 * v2) * (c2 * v1 - s2 * v2) + (s2 * v1 + c2 * v2) * (s2 * v1 + c2 * v2) =
      v1 * v1 + v2 * v2 :=
  complex_wave_unitary_norm (clifford2_double_angle_unit hunit)

/-- **CLIFFORD EXTERIOR WEDGE ANTISYMMETRY**:
    The 2D bivector grade `v1*w2 - v2*w1` is strictly skew-symmetric under swapping `(v, w)`. -/
theorem clifford2_wedge_antisymm (v1 v2 w1 w2 : F) :
    v1 * w2 - v2 * w1 = -(w1 * v2 - w2 * v1) := by
  rw [sub_def, sub_def, neg_add_rev, neg_neg, OrderedField.add_comm,
      OrderedField.mul_comm w2 v1, OrderedField.mul_comm w1 v2]

end Clifford2

-- ============================================================================
-- 2. KURAMOTO OSCILLATORS ON S^1: TANGENT ORTHOGONALITY & NON-SINGULARITY
-- ============================================================================

section KuramotoS1

variable {F : Type} [OrderedField F]

/-- **KURAMOTO TANGENT-SPACE ORTHOGONALITY**:
    For ANY unit oscillator `(ux, uy)` on `S^1` (`ux^2 + uy^2 = 1`), ANY forcing `(fx, fy)`,
    and ANY natural frequency `omega`, the combined velocity
      `vx = -omega*uy + (fx - (ux*fx + uy*fy)*ux)`
      `vy =  omega*ux + (fy - (ux*fx + uy*fy)*uy)`
    is strictly orthogonal to `(ux, uy)`: `<u, v> = 0`. -/
theorem kuramoto_tangent_orthogonal {ux uy fx fy omega : F} (hunit : ux * ux + uy * uy = 1) :
    let dot := ux * fx + uy * fy
    let vx := -(omega * uy) + (fx - dot * ux)
    let vy := omega * ux + (fy - dot * uy)
    ux * vx + uy * vy = 0 := by
  dsimp only
  let d := ux * fx + uy * fy
  rw [sub_def, sub_def, OrderedField.left_distrib ux, OrderedField.left_distrib ux,
      OrderedField.left_distrib uy, OrderedField.left_distrib uy,
      mul_neg, mul_neg, mul_neg]
  have hrot : ux * (omega * uy) = uy * (omega * ux) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm ux omega, OrderedField.mul_assoc omega ux uy,
        OrderedField.mul_comm ux uy, ← OrderedField.mul_assoc omega uy ux,
        OrderedField.mul_comm (omega * uy) ux]
    rw [OrderedField.mul_comm uy (omega * ux), OrderedField.mul_assoc omega ux uy,
        OrderedField.mul_comm ux (omega * uy), OrderedField.mul_assoc omega uy ux,
        OrderedField.mul_comm uy ux]
  have hd1 : ux * (d * ux) = d * (ux * ux) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm ux d, OrderedField.mul_assoc]
  have hd2 : uy * (d * uy) = d * (uy * uy) := by
    rw [← OrderedField.mul_assoc, OrderedField.mul_comm uy d, OrderedField.mul_assoc]
  rw [hrot, hd1, hd2]
  let R := uy * (omega * ux)
  let A := ux * fx
  let B := uy * fy
  let D1 := -(d * (ux * ux))
  let D2 := -(d * (uy * uy))
  change (-R + (A + D1)) + (R + (B + D2)) = 0
  have hcancelR : (-R + (A + D1)) + (R + (B + D2)) = (A + B) + (D1 + D2) := by
    rw [OrderedField.add_assoc (-R), ← OrderedField.add_assoc (A + D1) R (B + D2),
        OrderedField.add_comm (A + D1) R, OrderedField.add_assoc R (A + D1) (B + D2),
        ← OrderedField.add_assoc (-R) R, neg_add, OrderedField.zero_add,
        OrderedField.add_assoc A D1 (B + D2), ← OrderedField.add_assoc D1 B D2,
        OrderedField.add_comm D1 B, OrderedField.add_assoc B D1 D2,
        ← OrderedField.add_assoc A B]
  rw [hcancelR]
  have hDsum : D1 + D2 = -d := by
    change -(d * (ux * ux)) + -(d * (uy * uy)) = -d
    rw [← neg_add_rev, ← OrderedField.left_distrib d (ux * ux) (uy * uy), hunit, mul_one]
  rw [hDsum]
  exact OrderedField.add_neg d

/-- **UNCONDITIONAL NON-SINGULARITY OF EULER-PROJECTED KURAMOTO STEP**:
    Whenever `ux^2 + uy^2 = 1` and `ux*vx + uy*vy = 0`, for ANY step size `dt`:
      `(ux + dt*vx)^2 + (uy + dt*vy)^2 = 1 + dt^2 * (vx^2 + vy^2) >= 1 > 0`.
    Thus the `S^1` normalization denominator NEVER vanishes or causes NaN gradients! -/
theorem kuramoto_step_nonsingular {ux uy vx vy dt : F}
    (hunit : ux * ux + uy * uy = 1) (horth : ux * vx + uy * vy = 0) :
    (ux + dt * vx) * (ux + dt * vx) + (uy + dt * vy) * (uy + dt * vy) =
      1 + (dt * dt) * (vx * vx + vy * vy) ∧
    1 ≤ (ux + dt * vx) * (ux + dt * vx) + (uy + dt * vy) * (uy + dt * vy) ∧
    0 < (ux + dt * vx) * (ux + dt * vx) + (uy + dt * vy) * (uy + dt * vy) := by
  have hexp : ∀ a b : F, (a + dt * b) * (a + dt * b) =
      a * a + (dt * dt) * (b * b) + (dt * (a * b) + dt * (a * b)) := fun a b => by
    rw [right_distrib, OrderedField.left_distrib, OrderedField.left_distrib]
    have e1 : dt * b * (dt * b) = dt * dt * (b * b) := by
      rw [OrderedField.mul_assoc, ← OrderedField.mul_assoc b dt b, OrderedField.mul_comm b dt,
          OrderedField.mul_assoc dt b b, ← OrderedField.mul_assoc]
    have e2 : a * (dt * b) = dt * (a * b) := by
      rw [← OrderedField.mul_assoc, OrderedField.mul_comm a dt, OrderedField.mul_assoc]
    have e3 : dt * b * a = dt * (a * b) := by
      rw [OrderedField.mul_assoc, OrderedField.mul_comm b a]
    rw [e1, e2, e3]
    let A := a * a; let B := dt * dt * (b * b); let X := dt * (a * b)
    change (A + X) + (X + B) = (A + B) + (X + X)
    rw [OrderedField.add_comm X B, OrderedField.add_assoc A X, ← OrderedField.add_assoc X B X,
        OrderedField.add_comm X B, OrderedField.add_assoc B X X, ← OrderedField.add_assoc A B]
  have heq : (ux + dt * vx) * (ux + dt * vx) + (uy + dt * vy) * (uy + dt * vy) =
      1 + (dt * dt) * (vx * vx + vy * vy) := by
    rw [hexp ux vx, hexp uy vy]
    let A1 := ux * ux; let B1 := dt * dt * (vx * vx); let X1 := dt * (ux * vx)
    let A2 := uy * uy; let B2 := dt * dt * (vy * vy); let X2 := dt * (uy * vy)
    change ((A1 + B1) + (X1 + X1)) + ((A2 + B2) + (X2 + X2)) =
      1 + dt * dt * (vx * vx + vy * vy)
    have hrearr :
        ((A1 + B1) + (X1 + X1)) + ((A2 + B2) + (X2 + X2)) =
        ((A1 + A2) + (B1 + B2)) + ((X1 + X2) + (X1 + X2)) := by
      have hmid : ∀ p1 q1 p2 q2 : F, (p1 + q1) + (p2 + q2) = (p1 + p2) + (q1 + q2) :=
        fun p1 q1 p2 q2 => by
          rw [OrderedField.add_assoc p1 q1, ← OrderedField.add_assoc q1 p2 q2,
              OrderedField.add_comm q1 p2, OrderedField.add_assoc p2 q1 q2,
              ← OrderedField.add_assoc p1 p2]
      rw [hmid (A1 + B1) (X1 + X1) (A2 + B2) (X2 + X2), hmid A1 B1 A2 B2, hmid X1 X1 X2 X2]
    rw [hrearr]
    have hcross : X1 + X2 = 0 := by
      change dt * (ux * vx) + dt * (uy * vy) = 0
      rw [← OrderedField.left_distrib dt, horth, mul_zero]
    have hB : B1 + B2 = dt * dt * (vx * vx + vy * vy) := by
      change dt * dt * (vx * vx) + dt * dt * (vy * vy) = dt * dt * (vx * vx + vy * vy)
      rw [← OrderedField.left_distrib]
    rw [hunit, hB, hcross, add_zero, add_zero]
  have hnn : 0 ≤ (dt * dt) * (vx * vx + vy * vy) :=
    OrderedField.mul_nonneg (sq_nonneg dt) (add_le_add (sq_nonneg vx) (sq_nonneg vy) |> fun h => by
      rw [add_zero] at h; exact h)
  have hge1 : 1 ≤ 1 + (dt * dt) * (vx * vx + vy * vy) := by
    have h := OrderedField.add_le_add_left hnn (1 : F)
    rw [add_zero] at h; exact h
  rw [heq]
  exact ⟨rfl, hge1, lt_of_lt_of_le zero_lt_one hge1⟩

end KuramotoS1

-- ============================================================================
-- 3. STÖRMER-VERLET SYMPLECTIC FLOW: LIOUVILLE VOLUME & TIME-REVERSIBILITY
-- ============================================================================

section SymplecticVerlet

variable {F : Type} [OrderedField F]

def det2 (a b c d : F) : F := a * d - b * c

/-- **LIOUVILLE PHASE-SPACE VOLUME PRESERVATION**:
    The 2x2 Jacobian of the 3-stage Störmer-Verlet Leapfrog step
      `J = [[1, 0], [k2, 1]] * [[1, m], [0, 1]] * [[1, 0], [k1, 1]]`
    has determinant identically equal to `1` for ALL potential/kinetic Hessians `k1, m, k2`! -/
theorem symplectic_verlet_det_one (k1 m k2 : F) :
    let j11 := 1 + m * k1
    let j12 := m
    let j21 := k2 * (1 + m * k1) + k1
    let j22 := k2 * m + 1
    det2 j11 j12 j21 j22 = 1 := by
  dsimp only [det2]
  rw [OrderedField.left_distrib (1 + m * k1), mul_one,
      OrderedField.left_distrib m,
      OrderedField.mul_comm (1 + m * k1) (k2 * m),
      OrderedField.mul_comm k2 m, OrderedField.mul_assoc m k2 (1 + m * k1)]
  let P := m * (k2 * (1 + m * k1))
  let Q := m * k1
  change (P + (1 + Q)) - (P + Q) = 1
  rw [sub_def, neg_add_rev,
      OrderedField.add_assoc P (1 + Q) (-P + -Q),
      OrderedField.add_comm (1 + Q) (-P + -Q),
      ← OrderedField.add_assoc P (-P + -Q) (1 + Q),
      ← OrderedField.add_assoc P (-P) (-Q),
      OrderedField.add_neg, OrderedField.zero_add,
      OrderedField.add_comm (-Q) (1 + Q),
      OrderedField.add_assoc 1 Q (-Q),
      OrderedField.add_neg, add_zero]

/-- One Störmer-Verlet Symplectic Leapfrog step with half-step `h = dt / 2`. -/
def verletStep (f g : F → F) (h q p : F) : F × F :=
  let p_half := p - h * f q
  let q_next := q + (h + h) * g p_half
  let p_next := p_half - h * f q_next
  (q_next, p_next)

/-- **EXACT TIME-REVERSIBILITY OF SYMPLECTIC LEAPFROG**:
    Running `verletStep` backward with `-h` recovers `(q, p)` identically
    for ARBITRARY learned neural potentials `f, g : F → F`! -/
theorem symplectic_verlet_reversible (f g : F → F) (h q p : F) :
    let res := verletStep f g h q p
    verletStep f g (-h) res.1 res.2 = (q, p) := by
  dsimp only [verletStep]
  have hp1 : (p - h * f q) - h * f (q + (h + h) * g (p - h * f q)) -
      -h * f (q + (h + h) * g (p - h * f q)) = p - h * f q := by
    rw [sub_def, neg_mul, neg_neg, sub_def, OrderedField.add_assoc, neg_add, add_zero]
  rw [hp1]
  have hq : q + (h + h) * g (p - h * f q) + (-h + -h) * g (p - h * f q) = q := by
    rw [← neg_add_rev h h, neg_mul, OrderedField.add_assoc, OrderedField.add_neg, add_zero]
  rw [hq]
  have hp2 : (p - h * f q) - -h * f q = p := by
    rw [sub_def, neg_mul, neg_neg, sub_def, OrderedField.add_assoc, neg_add, add_zero]
  rw [hp2]

end SymplecticVerlet

-- ============================================================================
-- 4. DIHEDRAL GROUP D_4 EQUIVARIANCE ON 3x3 DISCRETE KERNELS
-- ============================================================================

section DihedralD4

abbrev Grid3 := Fin 3 × Fin 3

def rot90 (p : Grid3) : Grid3 := (p.2, ⟨2 - p.1.val, by omega⟩)
def flipH (p : Grid3) : Grid3 := (p.1, ⟨2 - p.2.val, by omega⟩)

/-- **EXACT D_4 GROUP PRESENTATION ON 3x3 CONVOLUTION KERNELS**:
    `r^4 = id`, `s^2 = id`, and `s ∘ r ∘ s = r^3` hold for EVERY grid coordinate! -/
theorem d4_group_presentation :
    (∀ r c : Fin 3, rot90 (rot90 (rot90 (rot90 (r, c)))) = (r, c)) ∧
    (∀ r c : Fin 3, flipH (flipH (r, c)) = (r, c)) ∧
    (∀ r c : Fin 3, flipH (rot90 (flipH (r, c))) = rot90 (rot90 (rot90 (r, c)))) := by
  decide

/-- Every generator of `D_4` is a bijection on the 9 kernel entries (zero information loss). -/
theorem d4_generators_bijective :
    (∀ r1 c1 r2 c2 : Fin 3, rot90 (r1, c1) = rot90 (r2, c2) → (r1, c1) = (r2, c2)) ∧
    (∀ r1 c1 r2 c2 : Fin 3, flipH (r1, c1) = flipH (r2, c2) → (r1, c1) = (r2, c2)) := by
  decide

end DihedralD4

-- ============================================================================
-- 5. TROPICAL SEMIRING (R, max, +) MORPHOLOGY: SHIFT EQUIVARIANCE & 1-LIPSCHITZ
-- ============================================================================

section TropicalMorphology

variable {F : Type} [OrderedField F]

/-- **TROPICAL ILLUMINATION-SHIFT EQUIVARIANCE**:
    Adding a constant bias `c` to the image commutes identically with Tropical Dilation! -/
theorem tropical_shift_equivariant (a b s1 s2 c : F) :
    maxF ((a + c) + s1) ((b + c) + s2) = maxF (a + s1) (b + s2) + c := by
  have ha : (a + c) + s1 = (a + s1) + c := by
    rw [OrderedField.add_assoc, OrderedField.add_comm c s1, ← OrderedField.add_assoc]
  have hb : (b + c) + s2 = (b + s2) + c := by
    rw [OrderedField.add_assoc, OrderedField.add_comm c s2, ← OrderedField.add_assoc]
  rw [ha, hb]
  unfold maxF
  by_cases h : a + s1 ≤ b + s2
  · have hc : (a + s1) + c ≤ (b + s2) + c := add_le_add_right h c
    simp [h, hc]
  · have hnc : ¬ ((a + s1) + c ≤ (b + s2) + c) := by
      intro hc
      have hback := add_le_add_right hc (-c)
      rw [OrderedField.add_assoc, OrderedField.add_neg, add_zero,
          OrderedField.add_assoc, OrderedField.add_neg, add_zero] at hback
      exact h hback
    simp [h, hnc]

/-- **TROPICAL 1-LIPSCHITZ NON-EXPANSIVENESS (`L_inf`)**:
    For ANY structuring element weights `s1, s2`, if `|a - a'| <= d` and `|b - b'| <= d`,
    then `|max(a + s1, b + s2) - max(a' + s1, b' + s2)| <= d` (zero noise amplification!). -/
theorem tropical_dilation_lipschitz_one {a b a' b' s1 s2 d : F}
    (ha : absF (a - a') ≤ d) (hb : absF (b - b') ≤ d) :
    absF (maxF (a + s1) (b + s2) - maxF (a' + s1) (b' + s2)) ≤ d := by
  have ⟨ha_lo, ha_hi⟩ := absF_le_iff.mp ha
  have ⟨hb_lo, hb_hi⟩ := absF_le_iff.mp hb
  -- Helper: x - y <= d -> x <= y + d, and -d <= x - y -> y <= x + d
  have le_add_of_sub : ∀ x y : F, x - y ≤ d → x ≤ y + d := fun x y h => by
    have h1 := add_le_add_right h y
    rw [sub_def, OrderedField.add_assoc, neg_add, add_zero, OrderedField.add_comm d y] at h1
    exact h1
  have sub_le_of_le_add : ∀ x y : F, x ≤ y + d → x - y ≤ d := fun x y h => by
    have h1 := add_le_add_right h (-y)
    rw [OrderedField.add_comm y d, OrderedField.add_assoc, OrderedField.add_neg, add_zero] at h1
    exact h1
  have neg_le_sub_of_le_add : ∀ x y : F, y ≤ x + d → -d ≤ x - y := fun x y h => by
    have h1 := add_le_add_right h (-y + -d)
    have hlhs : y + (-y + -d) = -d := by
      rw [← OrderedField.add_assoc, OrderedField.add_neg, OrderedField.zero_add]
    have hrhs : (x + d) + (-y + -d) = x - y := by
      rw [OrderedField.add_comm (-y) (-d), OrderedField.add_assoc x d (-d + -y),
          ← OrderedField.add_assoc d (-d) (-y), OrderedField.add_neg, OrderedField.zero_add]
      rfl
    rw [hlhs, hrhs] at h1
    exact h1
  have ha1 : a ≤ a' + d := le_add_of_sub a a' ha_hi
  have hb1 : b ≤ b' + d := le_add_of_sub b b' hb_hi
  have ha2 : a' ≤ a + d := by
    have h1 := add_le_add_right ha_lo (a' + d)
    have hlhs : -d + (a' + d) = a' := by
      rw [OrderedField.add_comm a' d, ← OrderedField.add_assoc, neg_add, OrderedField.zero_add]
    have hrhs : (a - a') + (a' + d) = a + d := by
      rw [sub_def, OrderedField.add_assoc a (-a') (a' + d),
          ← OrderedField.add_assoc (-a') a' d, neg_add, OrderedField.zero_add]
    rw [hlhs, hrhs] at h1; exact h1
  have hb2 : b' ≤ b + d := by
    have h1 := add_le_add_right hb_lo (b' + d)
    have hlhs : -d + (b' + d) = b' := by
      rw [OrderedField.add_comm b' d, ← OrderedField.add_assoc, neg_add, OrderedField.zero_add]
    have hrhs : (b - b') + (b' + d) = b + d := by
      rw [sub_def, OrderedField.add_assoc b (-b') (b' + d),
          ← OrderedField.add_assoc (-b') b' d, neg_add, OrderedField.zero_add]
    rw [hlhs, hrhs] at h1; exact h1
  have hmax_le1 : maxF (a + s1) (b + s2) ≤ maxF (a' + s1) (b' + s2) + d := by
    apply maxF_le
    · have h1 : a + s1 ≤ (a' + d) + s1 := add_le_add_right ha1 s1
      have h2 : (a' + d) + s1 = (a' + s1) + d := by
        rw [OrderedField.add_assoc, OrderedField.add_comm d s1, ← OrderedField.add_assoc]
      rw [h2] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_left (a' + s1) (b' + s2)) d)
    · have h1 : b + s2 ≤ (b' + d) + s2 := add_le_add_right hb1 s2
      have h2 : (b' + d) + s2 = (b' + s2) + d := by
        rw [OrderedField.add_assoc, OrderedField.add_comm d s2, ← OrderedField.add_assoc]
      rw [h2] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_right (a' + s1) (b' + s2)) d)
  have hmax_le2 : maxF (a' + s1) (b' + s2) ≤ maxF (a + s1) (b + s2) + d := by
    apply maxF_le
    · have h1 : a' + s1 ≤ (a + d) + s1 := add_le_add_right ha2 s1
      have h2 : (a + d) + s1 = (a + s1) + d := by
        rw [OrderedField.add_assoc, OrderedField.add_comm d s1, ← OrderedField.add_assoc]
      rw [h2] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_left (a + s1) (b + s2)) d)
    · have h1 : b' + s2 ≤ (b + d) + s2 := add_le_add_right hb2 s2
      have h2 : (b + d) + s2 = (b + s2) + d := by
        rw [OrderedField.add_assoc, OrderedField.add_comm d s2, ← OrderedField.add_assoc]
      rw [h2] at h1
      exact OrderedField.le_trans h1 (add_le_add_right (le_maxF_right (a + s1) (b + s2)) d)
  rw [absF_le_iff]
  exact ⟨neg_le_sub_of_le_add _ _ hmax_le2, sub_le_of_le_add _ _ hmax_le1⟩

end TropicalMorphology

end ZenithMath.FrontierV4
