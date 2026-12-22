import Lean
open Lean Meta

/-- Fast Lean 4.36.0 declaration lookup strictly over a Spec's allowed `imports` (<5s!).
    Filters constants by the longest informative query token first before scoring. -/
private def hasSubstr (haystack needle : String) : Bool :=
  !needle.isEmpty && (haystack.splitOn needle).length > 1

private def isStopword (t : String) : Bool :=
  t == "of" || t == "on" || t == "at" || t == "in" || t == "to" || t == "by" || t == "eq" || t == "ne" || t == "le" || t == "lt" || t == "univ" || t == "the"

private def splitTokens (s : String) : List String :=
  ((s.replace "." "_").splitOn "_").map String.toLower |>.filter (fun t => t.length >= 2)

private def scoreName (cand : String) (qRaw : String) (qToks : List String) : Nat :=
  let cl := cand.toLower
  let ql := qRaw.toLower
  let exactSub := if hasSubstr cl ql then 30 else 0
  let cToks := splitTokens cand
  let overlap := qToks.foldl (fun acc qt =>
    let wExact := if isStopword qt then 1 else 8
    let wSub := if isStopword qt then 0 else 3
    if cToks.any (fun ct => ct == qt) then acc + wExact
    else if hasSubstr cl qt then acc + wSub
    else acc) 0
  let shortBonus := if cand.length < 48 then 2 else 0
  exactSub + overlap + shortBonus

def main (args : List String) : IO Unit := do
  let importsArg :: queries := args | return
  if queries.isEmpty then return
  let impNames := (importsArg.splitOn ",").filter (· != "") |>.map String.toName
  if impNames.isEmpty then return
  initSearchPath (← findSysroot)
  let imports := impNames.toArray.map fun m => ({ module := m } : Import)
  let env ← importModules imports {}
  let coreCtx : Core.Context := { fileName := "<suggest>", fileMap := default }
  for q in queries.take 3 do
    let qToks := splitTokens q
    let infoToks := qToks.filter (fun t => !isStopword t)
    let anchor := infoToks.foldl (fun best t => if t.length > best.length then t else best) ""
    let anchor := if anchor.isEmpty then q.toLower else anchor
    if anchor.isEmpty then continue
    let bestRef ← IO.mkRef (#[] : Array (Nat × Name))
    env.constants.map₁.forM fun nm ci => do
      if !nm.isInternal && !nm.isInternalDetail then
        match ci with
        | .thmInfo _ | .defnInfo _ =>
          let ns := nm.toString
          if hasSubstr ns.toLower anchor then
            let s := scoreName ns q qToks
            if s >= 8 then
              bestRef.modify (·.push (s, nm))
        | _ => pure ()
    let best ← bestRef.get
    let sorted := best.qsort (fun a b => a.1 > b.1)
    let top := sorted.toList.take 8
    if !top.isEmpty then
      IO.println s!"Candidates in allowed imports matching `{q}`:"
      for (_, nm) in top do
        if let some ci := env.find? nm then
          let (ppStr, _) ← (do
            let f ← (PrettyPrinter.ppExpr ci.type : MetaM Format).run'
            return f.pretty 110
          : CoreM String).toIO coreCtx { env := env }
          let oneLine := String.take (ppStr.replace "\n" " ") 180
          IO.println s!"  - {nm} : {oneLine}"
