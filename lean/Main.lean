import CoscientistGrader.Verifier

open CoscientistGrader

private def parseArgs (args : List String) : Except String VerifyConfig := do
  let rec go (m? c? s? e? : Option String) :
      List String → Except String (Option String × Option String × Option String × Option String)
    | [] => pure (m?, c?, s?, e?)
    | "--spec-module" :: v :: rest => go (some v) c? s? e? rest
    | "--candidate-olean" :: v :: rest => go m? (some v) s? e? rest
    | "--submission-const" :: v :: rest => go m? c? (some v) e? rest
    | "--expected-const" :: v :: rest => go m? c? s? (some v) rest
    | flag :: _ => throw s!"Unknown or incomplete argument: {flag}"
  let (m?, c?, s?, e?) ← go none none none none args
  let some m := m? | throw "Missing --spec-module"
  let some c := c? | throw "Missing --candidate-olean"
  let some s := s? | throw "Missing --submission-const"
  let some e := e? | throw "Missing --expected-const"
  pure {
    specModule := ← parseLeanName m
    candidateOlean := System.FilePath.mk c
    submissionConst := ← parseLeanName s
    expectedConst := ← parseLeanName e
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
