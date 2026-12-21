import CoscientistGrader.Verifier

open Lean CoscientistGrader

private def parseName (s : String) : Name :=
  s.splitOn "." |>.foldl Name.mkStr Name.anonymous

private def parseArgs (args : List String) : Except String VerifyConfig := do
  let mut specModule : Option Name := none
  let mut specOlean : Option System.FilePath := none
  let mut candidateOlean : Option System.FilePath := none
  let mut submissionConst : Option Name := none
  let mut expectedConst : Option Name := none
  let mut claimKind : ClaimKind := .direct
  let mut specOnly : Bool := false

  let mut rest := args
  while !rest.isEmpty do
    match rest with
    | "--spec-only" :: tl =>
      specOnly := true
      rest := tl
    | "--spec-module" :: v :: tl =>
      specModule := some (parseName v)
      rest := tl
    | "--spec-olean" :: v :: tl =>
      specOlean := some ⟨v⟩
      rest := tl
    | "--candidate-olean" :: v :: tl =>
      candidateOlean := some ⟨v⟩
      rest := tl
    | "--submission-const" :: v :: tl =>
      submissionConst := some (parseName v)
      rest := tl
    | "--expected-const" :: v :: tl =>
      expectedConst := some (parseName v)
      rest := tl
    | "--claim-kind" :: "direct" :: tl =>
      claimKind := .direct
      rest := tl
    | "--claim-kind" :: "canonical_negation" :: tl =>
      claimKind := .canonicalNegation
      rest := tl
    | "--claim-kind" :: bad :: _ =>
      throw s!"Unknown --claim-kind '{bad}' (expected 'direct' or 'canonical_negation')"
    | unknown :: _ =>
      throw s!"Unknown or incomplete argument: {unknown}"
    | [] =>
      break

  let some sm := specModule | throw "Missing required --spec-module"
  let some so := specOlean | throw "Missing required --spec-olean"
  let some ec := expectedConst | throw "Missing required --expected-const"
  if specOnly then
    return {
      specModule := sm
      specOlean := so
      expectedConst := ec
      claimKind := claimKind
      specOnly := true
    }
  let some co := candidateOlean | throw "Missing required --candidate-olean"
  let some sc := submissionConst | throw "Missing required --submission-const"
  return {
    specModule := sm
    specOlean := so
    candidateOlean := co
    submissionConst := sc
    expectedConst := ec
    claimKind := claimKind
    specOnly := false
  }

def main (args : List String) : IO UInt32 := do
  match parseArgs args with
  | .error msg =>
    let errJson := Json.mkObj [("ok", Json.bool false), ("error", Json.str msg)]
    IO.println errJson.compress
    return 2
  | .ok cfg =>
    let report ← verifyCandidate cfg
    IO.println report.toJson.compress
    return if report.ok then 0 else 1
