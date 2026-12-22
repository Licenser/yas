import Mathlib

/-!
Where GLADOS's moves in an answer come to rest on a card whose places are all alike: how far from the best that can be.
-/

open Finset

namespace Rest

variable {E : Type*} [DecidableEq E]

/-- **At rest a card of places alike is within `room * least` of the best.** `least` is how many more picks a token one expert must get than another for a
swap of the two to pay; no swap pays for any expert `a` off the card and `b` on it. Then no set of experts that the card can hold gets more picks a
token than those `held` and `least` for each of its places. Where moves are free, `least` is 0 and what is held is the best. -/
theorem rest_within (rate : E → ℝ) (rate_nonneg : ∀ e, 0 ≤ rate e) {least : ℝ} (least_nonneg : 0 ≤ least) (room : ℕ) (held other : Finset E)
    (full : held.card = room ∨ other ⊆ held) (fits : other.card ≤ room)
    (rest : ∀ a ∉ held, ∀ b ∈ held, rate a ≤ rate b + least) :
    ∑ e ∈ other, rate e ≤ ∑ e ∈ held, rate e + room * least := by
  have extra : (0 : ℝ) ≤ room * least := by positivity
  rcases full with full | sub
  swap
  · have := sum_le_sum_of_subset_of_nonneg sub fun e _ _ => rate_nonneg e
    linarith
  -- Those of `other` that are off the card are no more than those of the card that `other` lacks.
  have fewer : (other \ held).card ≤ (held \ other).card := by
    have := card_sdiff_add_card_inter other held
    have := card_sdiff_add_card_inter held other
    rw [inter_comm] at this; omega
  obtain ⟨match_, into, once⟩ : ∃ f : E → E, (∀ a ∈ other \ held, f a ∈ held \ other) ∧ Set.InjOn f (other \ held : Finset E) := by
    by_cases none : (other \ held) = ∅
    · exact ⟨id, by simp [none], by simp [none]⟩
    · obtain ⟨g⟩ := Function.Embedding.nonempty_of_card_le (α := (other \ held : Finset E)) (β := (held \ other : Finset E)) (by simpa using fewer)
      refine ⟨fun a => if h : a ∈ other \ held then g ⟨a, h⟩ else a, fun a ha => ?_, fun a ha b hb same => ?_⟩
      · simp only [dite_eq_left ha]; exact (g ⟨a, ha⟩).2
      · have ha' : a ∈ other \ held := ha
        have hb' : b ∈ other \ held := hb
        simp only [dite_eq_left ha', dite_eq_left hb'] at same
        exact congrArg Subtype.val (g.injective (Subtype.ext same))
  have swaps : ∑ a ∈ other \ held, rate a ≤ ∑ b ∈ held \ other, rate b + (other \ held).card * least := by
    calc ∑ a ∈ other \ held, rate a ≤ ∑ a ∈ other \ held, (rate (match_ a) + least) :=
          sum_le_sum fun a ha => rest a (mem_sdiff.1 ha).2 _ (mem_sdiff.1 (into a ha)).1
      _ = ∑ b ∈ (other \ held).image match_, rate b + (other \ held).card * least := by
          rw [sum_add_distrib, sum_image once, sum_const, nsmul_eq_mul]
      _ ≤ _ := by
          gcongr
          · intro e _ _; exact rate_nonneg e
          · exact image_subset_iff.2 into
  have some : ((other \ held).card : ℝ) * least ≤ room * least := by
    gcongr; exact (card_le_card sdiff_subset).trans fits
  have := sum_inter_add_sum_sdiff other held rate
  have := sum_inter_add_sum_sdiff held other rate
  rw [inter_comm] at this
  linarith

end Rest

/-! A proof with a gap would name `sorryAx` here, and the build would fail. -/

/-- info: 'Rest.rest_within' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in
#print axioms Rest.rest_within
