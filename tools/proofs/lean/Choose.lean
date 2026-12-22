import Mathlib

/-!
How GLADOS chooses the experts of a card for its first placement ( `Hottest::choose` in `plan/src/planner.rs` ): it goes through all experts, the
hottest first, and takes each that still fits. Here: what it takes fits, leaves no more than the later places hold, and has the most heat of all that do.
-/

open Finset

namespace Choose

variable {E : Type*} [DecidableEq E] (size : E → ℕ)

/-- How many of `held` are of size `s` or larger. -/
def count (held : Finset E) (s : ℕ) : ℕ := (held.filter fun e => s ≤ size e).card

/-- What `choose` checks: of each size `s` and larger, those held and those that still have to come of any size `t ≥ s` and larger fit. -/
def Fits (sizes : Finset ℕ) (most least : ℕ → ℕ) (held : Finset E) : Prop :=
  ∀ s ∈ sizes, ∀ t ∈ sizes, s ≤ t → count size held s + (least t - count size held t) ≤ most s

/-- Going through `order`, take each expert with which what is held still passes `ok`. -/
def greedy (ok : Finset E → Prop) [DecidablePred ok] : List E → Finset E → Finset E
  | [], held => held
  | e :: order, held => if ok (insert e held) then greedy ok order (insert e held) else greedy ok order held

/-! ### Counts of the sizes from `s` up to `t` -/

def within (held : Finset E) (s t : ℕ) : ℕ := (held.filter fun e => s ≤ size e ∧ size e < t).card

omit [DecidableEq E] in
theorem within_add (held : Finset E) {s u t : ℕ} (su : s ≤ u) (ut : u ≤ t) :
    within size held s t = within size held s u + within size held u t := by
  classical
  unfold within
  rw [← card_union_of_disjoint]
  · congr 1; ext e; simp only [mem_filter, mem_union]
    constructor
    · rintro ⟨h, a, b⟩
      rcases lt_or_ge (size e) u with c | c
      · exact Or.inl ⟨h, a, c⟩
      · exact Or.inr ⟨h, c, b⟩
    · rintro (⟨h, a, b⟩ | ⟨h, a, b⟩)
      · exact ⟨h, a, by omega⟩
      · exact ⟨h, by omega, b⟩
  · rw [disjoint_left]; intro e a b
    simp only [mem_filter] at a b; omega

omit [DecidableEq E] in
theorem count_eq (held : Finset E) {s N : ℕ} (below : ∀ e, size e < N) : count size held s = within size held s N := by
  unfold count within; congr 1; ext e; simp [below e]

omit [DecidableEq E] in
theorem within_mono {a b : Finset E} (h : a ⊆ b) (s t : ℕ) : within size a s t ≤ within size b s t :=
  card_le_card (filter_subset_filter _ h)

section Bounds

variable (Y : Finset ℕ) (m l : ℕ → ℤ)

/-- `Fits` as bounds on how many lie between any two sizes. -/
def Bounded (held : Finset E) : Prop := ∀ s ∈ Y, ∀ t ∈ Y, s ≤ t → (within size held s t : ℤ) ≤ m s - l t

/-- A bound that is reached. -/
def Tight (held : Finset E) (s t : ℕ) : Prop := s ∈ Y ∧ t ∈ Y ∧ s < t ∧ (within size held s t : ℤ) = m s - l t

variable {size Y m l}

omit [DecidableEq E] in
/-- Two reached bounds that cross make one that spans both. -/
theorem Tight.join {S : Finset E} (ok : Bounded size Y m l S) {a b c d : ℕ} (one : Tight size Y m l S a b) (two : Tight size Y m l S c d)
    (ac : a < c) (cb : c < b) (bd : b ≤ d) : Tight size Y m l S a d := by
  obtain ⟨ha, hb, _, one⟩ := one
  obtain ⟨hc, hd, _, two⟩ := two
  have inner := ok c hc b hb cb.le
  have outer := ok a ha d hd (by omega)
  have first := within_add size S ac.le (show c ≤ b by omega)
  have second := within_add size S cb.le bd
  have whole := within_add size S (show a ≤ b by omega) bd
  refine ⟨ha, hd, by omega, ?_⟩
  push_cast [first, second, whole] at *
  omega

/-- Where every expert of `T` that `S` lacks lies in a reached bound of `S`, `S` has as many as `T` between sizes that no such bound crosses. -/
theorem sweep {S T : Finset E} (okS : Bounded size Y m l S) (okT : Bounded size Y m l T)
    (stuck : ∀ e ∈ T, e ∉ S → ∃ s t, Tight size Y m l S s t ∧ s ≤ size e ∧ size e < t) (x : ℕ)
    (free : ∀ s t, Tight size Y m l S s t → ¬ (s < x ∧ x < t)) :
    ∀ u, x ≤ u → (∀ s t, Tight size Y m l S s t → ¬ (s < u ∧ u < t)) → within size T x u ≤ within size S x u := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  intro xu freeU
  let D := T.filter fun e => e ∉ S ∧ x ≤ size e ∧ size e < u
  by_cases none : D = ∅
  · refine card_le_card fun e he => ?_
    rw [mem_filter] at he ⊢
    refine ⟨?_, he.2⟩
    by_contra out
    have : e ∈ D := mem_filter.2 ⟨he.1, out, he.2⟩
    simp [none] at this
  · obtain ⟨e, he, largest⟩ := exists_max_image D size (ne_empty_iff_nonempty.1 none)
    obtain ⟨eT, eS, xe, eu⟩ := mem_filter.1 he
    classical
    have some := stuck e eT eS
    let s := Nat.find some
    obtain ⟨t, tight, se, et⟩ := Nat.find_spec some
    change Tight size Y m l S s t at tight
    change s ≤ size e at se
    have first : ∀ s' < s, ¬ ∃ t, Tight size Y m l S s' t ∧ s' ≤ size e ∧ size e < t := fun s' h => Nat.find_min some h
    have xs : x ≤ s := by by_contra h; exact free s t tight (by omega)
    have tu : t ≤ u := by by_contra h; exact freeU s t tight (by omega)
    have freeS : ∀ s' t', Tight size Y m l S s' t' → ¬ (s' < s ∧ s < t') := by
      rintro s' t' other ⟨a, b⟩
      by_cases h : size e < t'
      · exact first s' a ⟨t', other, by omega, h⟩
      · exact first s' a ⟨t, other.join okS tight a b (by omega), by omega, et⟩
    have low := ih s (by omega) xs freeS
    have mid : (within size T s t : ℤ) ≤ within size S s t := by
      rw [tight.2.2.2]; exact okT s tight.1 t tight.2.1 tight.2.2.1.le
    have high : within size T t u ≤ within size S t u := by
      refine card_le_card fun a ha => ?_
      rw [mem_filter] at ha ⊢
      refine ⟨?_, ha.2⟩
      by_contra out
      have := largest a (mem_filter.2 ⟨ha.1, out, by omega, ha.2.2⟩)
      omega
    have st := tight.2.2.1
    rw [within_add size T xs (show s ≤ u by omega), within_add size T st.le tu,
      within_add size S xs (show s ≤ u by omega), within_add size S st.le tu]
    omega

/-- An expert that does not fit any more lies in a reached bound. -/
theorem stuck_of_not {S : Finset E} (ok : Bounded size Y m l S) {e : E} (no : ¬ Bounded size Y m l (insert e S)) :
    ∃ s t, Tight size Y m l S s t ∧ s ≤ size e ∧ size e < t := by
  unfold Bounded at no
  push Not at no
  obtain ⟨s, hs, t, ht, st, beyond⟩ := no
  have old := ok s hs t ht st
  by_cases h : s ≤ size e ∧ size e < t
  · have more : within size (insert e S) s t ≤ within size S s t + 1 := by
      unfold within; rw [filter_insert, ite_eq_left h]; exact card_insert_le _ _
    exact ⟨s, t, ⟨hs, ht, by omega, by omega⟩, h⟩
  · have same : within size (insert e S) s t = within size S s t := by
      unfold within; rw [filter_insert, ite_eq_right h]
    omega

end Bounds

/-! ### Greedy choice -/

/-- **What greedy choice holds in the end has the most weight**, where fewer never fit worse and, of two sets that fit, the smaller can take one of
the larger. It also refuses for good. -/
theorem greedy_best (ok : Finset E → Prop) [DecidablePred ok] (fewer : ∀ A B, A ⊆ B → ok B → ok A)
    (more : ∀ S T, ok S → ok T → S.card < T.card → ∃ e ∈ T, e ∉ S ∧ ok (insert e S)) (heat : E → ℝ) :
    ∀ (order : List E) (seen held : Finset E), order.Pairwise (fun a b => heat b ≤ heat a) → order.Nodup → (∀ e ∈ order, e ∉ seen) →
      (∀ a ∈ seen, ∀ b ∈ order, heat b ≤ heat a) → held ⊆ seen → ok held → (∀ e ∈ seen, e ∉ held → ¬ ok (insert e held)) →
      (∀ c : ℝ, (∀ e ∈ seen, c ≤ heat e) → ∀ T, ok T → ∑ e ∈ T ∩ seen, (heat e - c) ≤ ∑ e ∈ held, (heat e - c)) →
      let last := greedy ok order held
      last ⊆ seen ∪ order.toFinset ∧ ok last ∧ (∀ e ∈ seen ∪ order.toFinset, e ∉ last → ¬ ok (insert e last)) ∧
      ∀ c : ℝ, (∀ e ∈ seen ∪ order.toFinset, c ≤ heat e) → ∀ T, ok T →
        ∑ e ∈ T ∩ (seen ∪ order.toFinset), (heat e - c) ≤ ∑ e ∈ last, (heat e - c) := by
  intro order
  induction order with
  | nil => intro seen held _ _ _ _ sub good refused best; simp only [greedy, List.toFinset_nil, union_empty]; exact ⟨sub, good, refused, best⟩
  | cons e order ih =>
    intro seen held sorted distinct fresh hotter sub good refused best
    rw [List.pairwise_cons] at sorted
    rw [List.nodup_cons] at distinct
    have eNew : e ∉ seen := fresh e (by simp)
    have eOut : e ∉ held := fun h => eNew (sub h)
    have grown : seen ∪ (e :: order).toFinset = insert e seen ∪ order.toFinset := by
      ext a; simp only [List.toFinset_cons, mem_union, mem_insert]; tauto
    -- The next state, whichever way the check goes.
    have step : ∀ next : Finset E, held ⊆ next → next ⊆ insert e seen → ok next → (e ∉ next → ¬ ok (insert e next)) →
        ∑ a ∈ next, (heat a - heat e) = ∑ a ∈ held, (heat a - heat e) →
        (∀ a ∈ insert e seen, a ∉ next → ¬ ok (insert a next)) ∧
        ∀ c : ℝ, (∀ a ∈ insert e seen, c ≤ heat a) → ∀ T, ok T → ∑ a ∈ T ∩ insert e seen, (heat a - c) ≤ ∑ a ∈ next, (heat a - c) := by
      intro next grow within fine turned same
      have refused' : ∀ a ∈ insert e seen, a ∉ next → ¬ ok (insert a next) := by
        intro a ha out fit
        rcases mem_insert.1 ha with rfl | ha
        · exact turned out fit
        · exact refused a ha (fun h => out (grow h)) (fewer _ _ (insert_subset_insert a grow) fit)
      refine ⟨refused', fun c low T okT => ?_⟩
      have many : (T ∩ insert e seen).card ≤ next.card := by
        by_contra h
        obtain ⟨a, ha, out, fit⟩ := more next (T ∩ insert e seen) fine (fewer _ _ inter_subset_left okT) (by omega)
        exact refused' a (mem_inter.1 ha).2 out fit
      have old := best (heat e) (fun a ha => hotter a ha e (by simp)) T okT
      have drop : ∑ a ∈ T ∩ insert e seen, (heat a - heat e) = ∑ a ∈ T ∩ seen, (heat a - heat e) := by
        by_cases h : e ∈ T
        · rw [inter_insert_of_mem h, sum_insert (by simp [eNew])]; simp
        · rw [inter_insert_of_notMem h]
      have shift (A : Finset E) : ∑ a ∈ A, (heat a - c) = ∑ a ∈ A, (heat a - heat e) + A.card * (heat e - c) := by
        rw [← nsmul_eq_mul, ← sum_const, ← sum_add_distrib]; exact sum_congr rfl fun a _ => by ring
      rw [shift, shift next, drop, same]
      have : (0 : ℝ) ≤ heat e - c := sub_nonneg.2 (low e (by simp))
      have : ((T ∩ insert e seen).card : ℝ) ≤ next.card := by exact_mod_cast many
      nlinarith
    have fresh' : ∀ a ∈ order, a ∉ insert e seen := by
      intro a ha h
      rcases mem_insert.1 h with rfl | h
      · exact distinct.1 ha
      · exact fresh a (by simp [ha]) h
    have hotter' : ∀ a ∈ insert e seen, ∀ b ∈ order, heat b ≤ heat a := by
      intro a ha b hb
      rcases mem_insert.1 ha with rfl | ha
      · exact sorted.1 b hb
      · exact hotter a ha b (by simp [hb])
    rw [grown]
    by_cases fit : ok (insert e held)
    · simp only [greedy, ite_eq_left fit]
      have := step (insert e held) (subset_insert _ _) (insert_subset_insert e sub) fit (fun h => absurd (mem_insert_self _ _) h)
        (by rw [sum_insert eOut]; simp)
      exact ih _ _ sorted.2 distinct.2 fresh' hotter' (insert_subset_insert e sub) fit this.1 this.2
    · simp only [greedy, ite_eq_right fit]
      have := step held (Subset.refl _) (sub.trans (subset_insert _ _)) good (fun _ => fit) rfl
      exact ih _ _ sorted.2 distinct.2 fresh' hotter' (sub.trans (subset_insert _ _)) good this.1 this.2

/-! ### `choose` -/

section Rust

variable [Fintype E] (sizes : Finset ℕ) (most least : ℕ → ℕ)

/-- A size above all others, so that "of size `s` and larger" is "from `s` up to `top`". -/
def top : ℕ := univ.sup size + sizes.sup id + 1

def upper (s : ℕ) : ℤ := if s = top size sizes then 0 else most s
def lower (t : ℕ) : ℤ := if t = top size sizes then 0 else least t

omit [DecidableEq E] in
theorem below (e : E) : size e < top size sizes := by
  have := le_sup (f := size) (mem_univ e); unfold top; omega

omit [DecidableEq E] in
theorem not_top {s : ℕ} (h : s ∈ sizes) : s < top size sizes := by
  have := le_sup (f := id) h; simp only [id] at this; unfold top; omega

omit [DecidableEq E] in
theorem fits_iff (held : Finset E) :
    Fits size sizes most least held ↔
      Bounded size (insert (top size sizes) sizes) (upper size sizes most) (lower size sizes least) held := by
  have cut {s t : ℕ} (st : s ≤ t) (ht : t ∈ sizes) : count size held s = within size held s t + count size held t := by
    rw [count_eq size held (below size sizes), count_eq size held (below size sizes)]
    exact within_add size held st (not_top size sizes ht).le
  constructor
  · intro ok s hs t ht st
    rcases mem_insert.1 hs with rfl | hs
    · rcases mem_insert.1 ht with rfl | ht
      · have : within size held (top size sizes) (top size sizes) = 0 := by
          unfold within; rw [card_eq_zero, filter_eq_empty_iff]; intro e _; omega
        simp [this, upper, lower]
      · have := not_top size sizes ht; omega
    · have ns := (not_top size sizes hs).ne
      rcases mem_insert.1 ht with rfl | ht
      · have := ok s hs s hs le_rfl
        rw [← count_eq size held (below size sizes)]
        simp only [upper, lower, ns, ite_false, ite_true]; omega
      · have nt := (not_top size sizes ht).ne
        have := ok s hs t ht st
        have := cut st ht
        simp only [upper, lower, ns, nt, ite_false]; omega
  · intro ok s hs t ht st
    have ns := (not_top size sizes hs).ne
    have nt := (not_top size sizes ht).ne
    have one := ok s (mem_insert_of_mem hs) t (mem_insert_of_mem ht) st
    have two := ok s (mem_insert_of_mem hs) _ (mem_insert_self _ _) (not_top size sizes hs).le
    rw [← count_eq size held (below size sizes)] at two
    simp only [upper, lower, ns, nt, ite_false, ite_true] at one two
    have := cut st ht
    omega

/-- A placement: of each size and larger, the card holds no more than `most`, and at least the `least` that later places have no room for. -/
def Placed (held : Finset E) : Prop := ∀ s ∈ sizes, count size held s ≤ most s ∧ least s ≤ count size held s

omit [DecidableEq E] [Fintype E] in
theorem Placed.fits {held : Finset E} (h : Placed size sizes most least held) : Fits size sizes most least held := by
  intro s hs t ht _
  have := h s hs; have := h t ht; omega

/-- **`choose` is right and best.** Where any placement exists, going through all experts, the hottest first, and taking each that still fits gives a
placement, and none has more heat on the card. -/
theorem choose_best [DecidablePred (Fits (E := E) size sizes most least)] (heat : E → ℝ) (heat_nonneg : ∀ e, 0 ≤ heat e) (order : List E)
    (all : ∀ e, e ∈ order) (distinct : order.Nodup) (hottest_first : order.Pairwise fun a b => heat b ≤ heat a)
    {other : Finset E} (placed : Placed size sizes most least other) :
    let held := greedy (Fits size sizes most least) order ∅
    Placed size sizes most least held ∧ ∀ T, Placed size sizes most least T → ∑ e ∈ T, heat e ≤ ∑ e ∈ held, heat e := by
  intro held
  have fewer : ∀ A B : Finset E, A ⊆ B → Fits size sizes most least B → Fits size sizes most least A := by
    intro A B sub ok
    rw [fits_iff] at ok ⊢
    intro s hs t ht st
    have := within_mono size sub s t
    have := ok s hs t ht st
    omega
  have zero {held : Finset E} : ∀ s t, Tight size (insert (top size sizes) sizes) (upper size sizes most) (lower size sizes least) held s t →
      ¬ (s < top size sizes ∧ top size sizes < t) := by
    rintro s t ⟨_, ht, _⟩ ⟨_, h⟩
    rcases mem_insert.1 ht with rfl | ht
    · omega
    · have := not_top size sizes ht; omega
  have more : ∀ S T : Finset E, Fits size sizes most least S → Fits size sizes most least T → S.card < T.card →
      ∃ e ∈ T, e ∉ S ∧ Fits size sizes most least (insert e S) := by
    intro S T okS okT lt
    by_contra no
    push Not at no
    rw [fits_iff] at okS okT
    have := sweep okS okT (fun e eT eS => stuck_of_not okS (by rw [← fits_iff]; exact no e eT eS)) 0 (fun _ _ _ => by omega)
      (top size sizes) (Nat.zero_le _) zero
    have whole (A : Finset E) : within size A 0 (top size sizes) = A.card := by
      unfold within; congr 1; ext e; simp [below size sizes e]
    rw [whole, whole] at this
    omega
  have start : Fits size sizes most least (∅ : Finset E) := fewer _ _ (empty_subset _) placed.fits
  obtain ⟨-, good, refused, best⟩ := greedy_best (Fits size sizes most least) fewer more heat order ∅ ∅ hottest_first distinct (by simp) (by simp)
    (Subset.refl _) start (by simp) (by simp)
  change Fits size sizes most least held at good
  have every (e : E) : e ∈ (∅ : Finset E) ∪ order.toFinset := by simp [all e]
  refine ⟨fun s hs => ⟨by have := good s hs s hs le_rfl; omega, ?_⟩, fun T okT => ?_⟩
  · have okS := (fits_iff size sizes most least held).1 good
    have okT := (fits_iff size sizes most least other).1 placed.fits
    have stuck : ∀ e ∈ other, e ∉ held → ∃ a b, Tight size (insert (top size sizes) sizes) (upper size sizes most) (lower size sizes least) held a b ∧
        a ≤ size e ∧ size e < b := fun e _ out => stuck_of_not okS (by rw [← fits_iff]; exact refused e (every e) out)
    -- From the largest sizes down.
    have down : ∀ n, ∀ s ∈ sizes, top size sizes - s = n → least s ≤ count size held s := by
      intro n
      induction n using Nat.strong_induction_on with
      | _ n ih =>
      intro s hs hn
      have ns := not_top size sizes hs
      by_cases free : ∀ a b, Tight size (insert (top size sizes) sizes) (upper size sizes most) (lower size sizes least) held a b → ¬ (a < s ∧ s < b)
      · have := sweep okS okT stuck s free (top size sizes) ns.le zero
        rw [← count_eq size other (below size sizes), ← count_eq size held (below size sizes)] at this
        exact (placed s hs).2.trans this
      · push Not at free
        obtain ⟨a, b, ⟨ha, hb, ab, reached⟩, as, sb⟩ := free
        have upto := okS a ha s (mem_insert_of_mem hs) as.le
        have parts := within_add size held as.le sb.le
        have rest := within_add size held sb.le (show b ≤ top size sizes by
          rcases mem_insert.1 hb with rfl | hb
          · exact le_rfl
          · exact (not_top size sizes hb).le)
        rw [← count_eq size held (below size sizes)] at rest
        rw [parts] at reached
        rcases mem_insert.1 hb with rfl | hb
        · simp only [lower, ns.ne, ite_false, ite_true] at reached upto
          push_cast at reached; omega
        · have nb := not_top size sizes hb
          have := ih (top size sizes - b) (by omega) b hb rfl
          rw [← count_eq size held (below size sizes)] at rest
          simp only [lower, ns.ne, nb.ne, ite_false] at reached upto
          push_cast at reached; omega
    exact down _ s hs rfl
  · have := best 0 (fun e _ => heat_nonneg e) T okT.fits
    have same : T ∩ (∅ ∪ order.toFinset) = T := inter_eq_left.2 fun e _ => every e
    rw [same] at this
    simpa using this

/-- How many places, told by their sizes, hold an expert of size `s`. -/
def room (places : Multiset ℕ) (s : ℕ) : ℕ := (places.filter fun p => s ≤ p).card

/-- The experts `held` fit the places `here`, and all others those `later`: of each size and larger there are no more than places as large. -/
def Lies (sizes : Finset ℕ) (here later : Multiset ℕ) (held : Finset E) : Prop :=
  ∀ s ∈ sizes, count size held s ≤ room here s ∧ count size heldᶜ s ≤ room later s

/-- **The first placement is the best there is.** Where the experts can lie in the places `here` and `later` at all, `choose` finds a way, and no
way has more heat in the places `here`. -/
theorem first_best (here later : Multiset ℕ)
    [DecidablePred (Fits (E := E) size sizes (room here) fun s => min (count size univ s - room later s) (room here s))]
    (heat : E → ℝ) (heat_nonneg : ∀ e, 0 ≤ heat e) (order : List E)
    (all : ∀ e, e ∈ order) (distinct : order.Nodup) (hottest_first : order.Pairwise fun a b => heat b ≤ heat a)
    {other : Finset E} (lies : Lies size sizes here later other) :
    let held := greedy (Fits size sizes (room here) fun s => min (count size univ s - room later s) (room here s)) order ∅
    Lies size sizes here later held ∧ ∀ T, Lies size sizes here later T → ∑ e ∈ T, heat e ≤ ∑ e ∈ held, heat e := by
  intro held
  have parts (T : Finset E) (s : ℕ) : count size T s + count size Tᶜ s = count size univ s := by
    unfold count
    rw [← card_union_of_disjoint (disjoint_filter_filter disjoint_compl_right), ← filter_union, union_compl]
  have placed {T : Finset E} (h : Lies size sizes here later T) :
      Placed size sizes (room here) (fun s => min (count size univ s - room later s) (room here s)) T := by
    intro s hs; have := h s hs; have := parts T s; beta_reduce; omega
  obtain ⟨good, best⟩ := choose_best size sizes (room here) (fun s => min (count size univ s - room later s) (room here s)) heat heat_nonneg order
    all distinct hottest_first (placed lies)
  refine ⟨fun s hs => ?_, fun T h => best T (placed h)⟩
  have mine := good s hs
  have := lies s hs; have := parts other s; have := parts held s
  change count size held s ≤ _ ∧ _ ≤ count size held s at mine
  beta_reduce at mine
  omega

/-- **Where misses cost between `low` and `high`**, what `choose` holds saves at least `low / high` of what the best placement saves. -/
theorem choose_within [DecidablePred (Fits (E := E) size sizes most least)] (heat : E → ℝ) (heat_nonneg : ∀ e, 0 ≤ heat e) (order : List E)
    (all : ∀ e, e ∈ order) (distinct : order.Nodup) (hottest_first : order.Pairwise fun a b => heat b ≤ heat a)
    (miss : E → ℝ) {low high : ℝ} (low_nonneg : 0 ≤ low) (above : ∀ e, low ≤ miss e) (under : ∀ e, miss e ≤ high)
    (T : Finset E) (placed : Placed size sizes most least T) :
    low * ∑ e ∈ T, heat e * miss e ≤ high * ∑ e ∈ greedy (Fits size sizes most least) order ∅, heat e * miss e := by
  have best := (choose_best size sizes most least heat heat_nonneg order all distinct hottest_first placed).2 T placed
  have none : 0 ≤ ∑ e ∈ T, heat e := sum_nonneg fun e _ => heat_nonneg e
  have most_ : ∑ e ∈ T, heat e * miss e ≤ high * ∑ e ∈ T, heat e := by
    rw [mul_sum]; exact sum_le_sum fun e _ => by nlinarith [heat_nonneg e, under e]
  have least_ : low * ∑ e ∈ greedy (Fits size sizes most least) order ∅, heat e ≤
      ∑ e ∈ greedy (Fits size sizes most least) order ∅, heat e * miss e := by
    rw [mul_sum]; exact sum_le_sum fun e _ => by nlinarith [heat_nonneg e, above e]
  by_cases some : ∃ e : E, True
  · obtain ⟨e, -⟩ := some
    have high_nonneg : 0 ≤ high := low_nonneg.trans ((above e).trans (under e))
    calc low * ∑ e ∈ T, heat e * miss e ≤ low * (high * ∑ e ∈ T, heat e) := mul_le_mul_of_nonneg_left most_ low_nonneg
      _ = high * (low * ∑ e ∈ T, heat e) := by ring
      _ ≤ high * (low * ∑ e ∈ greedy (Fits size sizes most least) order ∅, heat e) := by gcongr
      _ ≤ _ := mul_le_mul_of_nonneg_left least_ high_nonneg
  · have : IsEmpty E := ⟨fun e => some ⟨e, trivial⟩⟩
    simp [Finset.eq_empty_of_isEmpty]

end Rust

end Choose

/-! A proof with a gap would name `sorryAx` here, and the build would fail. -/

/-- info: 'Choose.choose_best' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Choose.choose_best

/-- info: 'Choose.choose_within' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Choose.choose_within

/-- info: 'Choose.first_best' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Choose.first_best
