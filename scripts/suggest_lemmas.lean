import Lean
open Lean Meta

/-- Fast Lean 4.36.0 declaration lookup strictly over a Spec's allowed `imports` (<5s!).
    Fixes longest-token anchor blindness (e.g. `Real.pi_gt_three` now surfaces `Real.two_le_pi` /
    `Real.pi_gt_d2` / `Real.pi_gt_314`, and `div_lt_iff` surfaces `div_lt_iff₀`). -/
private def hasSubstr (haystack needle : String) : Bool :=
  !needle.isEmpty && (haystack.splitOn needle).length > 1

private def isStopword (t : String) : Bool :=
  t == "of" || t == "on" || t == "at" || t == "in" || t == "to" || t == "by" ||
  t == "eq" || t == "ne" || t == "le" || t == "lt" || t == "ge" || t == "gt" ||
  t == "univ" || t == "the" || t == "and" || t == "or" || t == "not" || t == "iff" ||
  t == "is" || t == "has" || t == "with" || t == "from" || t == "for" || t == "self"

private def isGenericNamespace (t : String) : Bool :=
  t == "real" || t == "complex" || t == "nat" || t == "int" || t == "rat" ||
  t == "set" || t == "filter" || t == "metric" || t == "finset" || t == "measure" ||
  t == "function" || t == "topology" || t == "nnreal" || t == "ennreal" || t == "order"

private def isOrderTok (t : String) : Bool :=
  t == "lt" || t == "le" || t == "gt" || t == "ge" || t == "pos" || t == "nonneg" ||
  t == "one" || t == "two" || t == "three" || t == "four" || t == "zero" ||
  t == "d2" || t == "314"

private def splitTokens (s : String) : List String :=
  ((s.replace "." "_").splitOn "_").map String.toLower |>.filter (fun t => t.length >= 2)

private def queryNamespacePrefix (q : String) : String :=
  match q.splitOn "." with
  | ns :: _ :: _ => ns.toLower
  | _ => ""

private def stemMatch (a b : String) : Bool :=
  a == b || (a.length >= 3 && b.length >= 3 && (a.startsWith b || b.startsWith a))

private def scoreName (cand : String) (qRaw : String) (qNs : String) (qToks : List String) (coreToks : List String) (qHasOrder : Bool) : Nat :=
  let cl := cand.toLower
  let ql := qRaw.toLower
  let qBase := match ql.splitOn "." with | [] => ql | parts => parts.getLast!
  let cToks := splitTokens cand
  let exactPrefix := if cl.startsWith ql then 24 else 0
  let exactSub := if hasSubstr cl ql then 40 else if qBase.length >= 4 && hasSubstr cl qBase then 32 else 0
  let nsBonus :=
    if !qNs.isEmpty && (cl.startsWith (qNs ++ ".") || hasSubstr cl ("." ++ qNs ++ ".")) then 10 else 0
  let coreOverlap := coreToks.foldl (fun acc qt =>
    if cToks.any (fun ct => ct == qt) then acc + 14
    else if cToks.any (fun ct => stemMatch ct qt) then acc + 10
    else if qt.length >= 3 && hasSubstr cl qt then acc + 5
    else acc) 0
  let otherOverlap := qToks.foldl (fun acc qt =>
    if coreToks.contains qt then acc
    else if cToks.any (fun ct => ct == qt) then acc + 3
    else acc) 0
  let orderSynergy :=
    if qHasOrder && coreOverlap >= 10 && cToks.any isOrderTok then 6 else 0
  let shortBonus := if cand.length < 40 then 4 else if cand.length < 60 then 2 else 0
  let privatePenalty := if hasSubstr cl "aux" || hasSubstr cl "private" then 0 else 2
  exactPrefix + exactSub + nsBonus + coreOverlap + otherOverlap + orderSynergy + shortBonus + privatePenalty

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
    let qNs := queryNamespacePrefix q
    let infoToks := qToks.filter (fun t => !isStopword t)
    let specificToks := infoToks.filter (fun t => !isGenericNamespace t)
    let coreToks := if specificToks.isEmpty then infoToks else specificToks
    let coreToks := if coreToks.isEmpty then qToks else coreToks
    if coreToks.isEmpty then continue
    let qHasOrder := qToks.any isOrderTok
    let bestRef ← IO.mkRef (#[] : Array (Nat × Name))
    env.constants.map₁.forM fun nm ci => do
      if !nm.isInternal && !nm.isInternalDetail then
        match ci with
        | .thmInfo _ | .defnInfo _ =>
          let ns := nm.toString
          let nl := ns.toLower
          -- Match any distinctive core token instead of only the longest token!
          let hitsCore := coreToks.any (fun t =>
            if t.length >= 3 then hasSubstr nl t
            else (splitTokens ns).any (fun ct => ct == t))
          if hitsCore then
            let s := scoreName ns q qNs qToks coreToks qHasOrder
            if s >= 14 then
              bestRef.modify (·.push (s, nm))
        | _ => pure ()
    let best ← bestRef.get
    let sorted := best.qsort (fun a b => if a.1 != b.1 then a.1 > b.1 else a.2.toString.length < b.2.toString.length)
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
