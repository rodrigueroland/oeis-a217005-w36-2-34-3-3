/-!
Formal Lean 4 certificate for the lower bound
  OEIS A217005: a(34) = W(36; 2^34, 3, 3) >= 77.

Encoding:
  - Color 0 represents the 34 distinct singleton (2-AP-free) colors (used at most once each,
    i.e., total count of 0s <= 34).
  - Colors 1 and 2 must contain no monochromatic 3-term arithmetic progression (a, a+d, a+2d).

Author: Rodrigue ROLAND (ORCID 0009-0007-1319-7083)
Date:   2026-12-20
-/

def witness76 : Array Nat :=
  #[2,2,1,1,2,2,1,0,1,0,0,2,0,2,2,0,0,1,1,2,2,0,1,0,1,1,0,0,0,1,2,2,0,0,0,1,0,1,
    0,0,0,0,0,0,2,2,0,0,0,0,2,1,2,2,1,0,0,0,1,1,0,1,0,2,2,0,2,2,0,1,1,0,2,0,1,1]

def countZeros (arr : Array Nat) : Nat :=
  arr.foldl (fun acc x => if x == 0 then acc + 1 else acc) 0

def validAlphabet (arr : Array Nat) : Bool :=
  arr.all (fun x => x <= 2)

def noMono3APColor (arr : Array Nat) (c : Nat) : Bool :=
  let n := arr.size
  (List.range n).all fun a =>
    if arr[a]! != c then true
    else
      (List.range ((n - 1 - a) / 2)).all fun k =>
        let d := k + 1
        !(arr[a + d]! == c && arr[a + 2 * d]! == c)

def isValidA217005Witness (arr : Array Nat) (maxJokers : Nat) : Bool :=
  validAlphabet arr &&
  (countZeros arr <= maxJokers) &&
  noMono3APColor arr 1 &&
  noMono3APColor arr 2

theorem vdw_a217005_a34_ge_77 :
    witness76.size = 76 ∧ isValidA217005Witness witness76 34 = true := by
  decide +kernel
