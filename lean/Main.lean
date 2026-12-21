import CoscientistGrader.Verifier

open CoscientistGrader

private def parseArgs (args : List String) : Except String VerifyConfig := do
  let rec go (m? so? c? s? e? k? : Option String) :
      List String →
        Except String (Option String × Option String × Option String × Option String × Option String × Option String)
    | [] => pure (m?, so?, c?, s?, e?, k?)
    | "--spec-module" :: v :: rest => go (some v) so? c? s? e? k? rest
    | "--spec-olean" :: v :: rest => go m? (some v) c? s? e? k? rest
    | "--candidate-olean" :: v :: rest => go m? so? (some v) s? e? k? rest
    | "--submission-const" :: v :: rest => go m? so? c? (some v) e? k? rest
    | "--expected-const" :: v :: rest => go m? so? c? s? (some v) k? rest
    | "--claim-kind" :: v :: rest => go m? so? c? s? e? (some v) rest
    | flag :: _ => throw s!"Unknown or incomplete argument: {flag}"
  let (m?, so?, c?, s?, e?, k?) ← go none none none none none none args
  let some m := m? | throw "Missing --spec-module"
  let some so := so? | throw "Missing --spec-olean"
  let some c := c? | throw "Missing --candidate-olean"
  let some s := s? | throw "Missing --submission-const"
  let some e := e? | throw "Missing --expected-const"
  let claimKind ←
    match k?.getD "direct" with
    | "direct" => pure ClaimKind.direct
    | "canonical_negation" => pure ClaimKind.canonicalNegation
    | other => throw s!"Invalid --claim-kind '{other}' (expected 'direct' or 'canonical_negation')"
  pure {
    specModule := ← parseLeanName m
    specOlean := System.FilePath.mk so
    candidateOlean := System.FilePath.mk c
    submissionConst := ← parseLeanName s
    expectedConst := ← parseLeanName e
    claimKind := claimKind
  }

def main (args : List String) : IO UInt32 := do
  match parseArgs args with
  | .error msg =>
    let errJson := Lean.Json.mkObj [
      ("ok", Lean.Json.bool false),
      ("error", Lean.Json.str msg)
    ]
    IO.println errJson.compress
    return 2
  | .ok cfg =>
    let report ← verifyCandidate cfg
    IO.println report.toJson.compress
    return if report.ok then 0 else 1
