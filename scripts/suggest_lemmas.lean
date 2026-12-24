import Lean
open Lean Meta

/-- Fast Lean 4.36.0 declaration lookup strictly over a Spec's allowed `imports` (Harness V4).
    - Splits camelCase identifiers (e.g. `strictConvexOn_exp` -> `strict`, `convex`, `exp`).
    - Weights distinctive/longer tokens higher and drops `shortBonus` (which wrongly promoted `Real.exp`).
    - Explicit Mathlib 4.36 alias table so renamed lemmas (`div_lt_iff` -> `div_lt_iff₀`,
      `abs_add` -> `abs_add_le`, `Real.pi_gt_three` -> `Real.two_le_pi`, etc.) rank #1. -/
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

private def splitCamelChunk (s : String) : List String :=
  let rec go (cs : List Char) (cur : List Char) (acc : List String) : List String :=
    match cs with
    | [] =>
      let acc := if cur.isEmpty then acc else (String.ofList cur.reverse) :: acc
      acc.reverse
    | c :: rest =>
      if c.isUpper && !cur.isEmpty then
        let prev := cur.head!
        if prev.isLower || prev.isDigit then
          go rest [c.toLower] ((String.ofList cur.reverse) :: acc)
        else
          go rest (c.toLower :: cur) acc
      else
        go rest (c.toLower :: cur) acc
  go s.toList [] []

private def splitTokens (s : String) : List String :=
  let rawParts := ((s.replace "." "_").splitOn "_").filter (!·.isEmpty)
  let expanded := rawParts.flatMap splitCamelChunk
  let lowered := rawParts.map String.toLower
  (expanded ++ lowered).eraseDups.filter (fun t => t.length >= 2)

private def queryNamespacePrefix (q : String) : String :=
  match q.splitOn "." with
  | ns :: _ :: _ => ns.toLower
  | _ => ""

private def stemMatch (a b : String) : Bool :=
  a == b || (a.length >= 4 && b.length >= 4 && (a.startsWith b || b.startsWith a))

private def aliasTargets (qRaw : String) : List String :=
  let ql := qRaw.toLower
  let qBase := match ql.splitOn "." with | [] => ql | parts => parts.getLast!
  match qBase with
  | "div_lt_iff" => ["div_lt_iff₀"]
  | "lt_div_iff" => ["lt_div_iff₀"]
  | "div_le_iff" => ["div_le_iff₀"]
  | "le_div_iff" => ["le_div_iff₀"]
  | "div_eq_iff" => ["div_eq_iff_of_ne_zero", "div_eq_iff"]
  | "abs_add" => ["abs_add_le"]
  | "norm_add" => ["norm_add_le"]
  | "mul_div_cancel" => ["mul_div_cancel_right₀", "mul_div_cancel_left₀"]
  | "div_mul_cancel" => ["div_mul_cancel₀"]
  | "pi_gt_three" => ["Real.two_le_pi", "Real.pi_gt_d2", "Real.pi_gt_314", "Real.pi_pos"]
  | "pi_lt_four" => ["Real.pi_lt_four", "Real.pi_le_four", "Real.pi_lt_d2"]
  | "strictconvexon_exp" => ["strictConvexOn_of_slope_strict_mono_adjacent", "strictConvexOn_of_deriv2_pos", "strictConvexOn_exp"]
  | "strictconcaveon_log" | "strictconcaveon_log_ioi" => ["strictConcaveOn_of_slope_strict_anti_adjacent", "strictConcaveOn_of_deriv2_neg", "strictConcaveOn_log_Ioi"]
  | "convexon_abs" => ["convexOn_univ_abs", "convexOn_abs", "ConvexOn"]
  | _ => []

private def tokWeight (t : String) : Nat :=
  if t.length >= 7 then 20
  else if t.length >= 5 then 16
  else 12

private def scoreName (cand : String) (qRaw : String) (qNs : String) (qToks : List String) (coreToks : List String) (qHasOrder : Bool) (aliases : List String) : Nat :=
  let cl := cand.toLower
  let ql := qRaw.toLower
  let qBase := match ql.splitOn "." with | [] => ql | parts => parts.getLast!
  let cToks := splitTokens cand
  let aliasBonus :=
    if aliases.any (fun a =>
      let al := a.toLower
      cl == al || cl.endsWith ("." ++ al)) then 120
    else if aliases.any (fun a => hasSubstr cl a.toLower) then 65
    else 0
  let exactPrefix := if cl.startsWith ql then 24 else 0
  let exactSub :=
    if cl == ql || cl.endsWith ("." ++ qBase) then 55
    else if hasSubstr cl ql then 40
    else if qBase.length >= 4 && hasSubstr cl qBase then 32
    else 0
  let nsBonus :=
    if !qNs.isEmpty && (cl.startsWith (qNs ++ ".") || hasSubstr cl ("." ++ qNs ++ ".")) then 8 else 0
  let coreOverlap := coreToks.foldl (fun acc qt =>
    let w := tokWeight qt
    if cToks.any (fun ct => ct == qt) then acc + w
    else if cToks.any (fun ct => stemMatch ct qt) then acc + (w * 3) / 4
    else if qt.length >= 4 && hasSubstr cl qt then acc + w / 3
    else acc) 0
  let otherOverlap := qToks.foldl (fun acc qt =>
    if coreToks.contains qt then acc
    else if cToks.any (fun ct => ct == qt) then acc + 3
    else acc) 0
  let orderSynergy :=
    if qHasOrder && coreOverlap >= 12 && cToks.any isOrderTok then 6 else 0
  let privatePenalty := if hasSubstr cl "aux" || hasSubstr cl "private" then 0 else 2
  aliasBonus + exactPrefix + exactSub + nsBonus + coreOverlap + otherOverlap + orderSynergy + privatePenalty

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
    let aliases := aliasTargets q
    let infoToks := qToks.filter (fun t => !isStopword t)
    let specificToks := infoToks.filter (fun t => !isGenericNamespace t)
    let coreToks := if specificToks.isEmpty then infoToks else specificToks
    let coreToks := if coreToks.isEmpty then qToks else coreToks
    if coreToks.isEmpty && aliases.isEmpty then continue
    let qHasOrder := qToks.any isOrderTok
    let bestRef ← IO.mkRef (#[] : Array (Nat × Name))
    env.constants.map₁.forM fun nm ci => do
      if !nm.isInternal && !nm.isInternalDetail then
        match ci with
        | .thmInfo _ | .defnInfo _ =>
          let ns := nm.toString
          let nl := ns.toLower
          let hitsAlias := aliases.any (fun a => hasSubstr nl a.toLower)
          let hitsCore := hitsAlias || coreToks.any (fun t =>
            if t.length >= 3 then hasSubstr nl t
            else (splitTokens ns).any (fun ct => ct == t))
          if hitsCore then
            let s := scoreName ns q qNs qToks coreToks qHasOrder aliases
            if s >= 16 then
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
