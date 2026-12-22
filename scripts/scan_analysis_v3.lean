import Lean
open Lean Meta

/-- Universe-instantiating (`u := 0`) kernel scanner for Mathlib 4.36.0 Analysis/MeasureTheory/Topology!
    Instantiating `levelParams` to `Level.zero` unlocks ~10x more self-contained Mathlib theorems
    as monomorphic `Spec.TargetStatement : Prop` targets! -/
private def extractAllForallBinders (e : Expr) : List (String × String × Bool) :=
  let rec go (e : Expr) (acc : List (String × String × Bool)) : List (String × String × Bool) :=
    match e with
    | .forallE nm _ body bi =>
      let biStr := match bi with
        | .default => "explicit"
        | .implicit => "implicit"
        | .strictImplicit => "strict"
        | .instImplicit => "inst"
      go body ((nm.toString, biStr, body.hasLooseBVars) :: acc)
    | _ => acc.reverse
  go e []

def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  for modStr in args do
    let modName := modStr.toName
    try
      let env ← importModules #[{ module := modName }] {}
      let some modIdx := env.getModuleIdx? modName | continue
      let modData := env.header.moduleData[modIdx.toNat]!
      let coreCtx : Core.Context := { fileName := "<scan>", fileMap := default }
      let mut emitted := 0
      for nm in modData.constNames do
        if emitted >= 25 then break
        if let some (.thmInfo ti) := env.find? nm then
          if !nm.isInternal && !nm.isInternalDetail && ti.levelParams.length <= 3 then
            let used := ti.value.getUsedConstants
            if used.size >= 4 then
              let intraFile := used.any fun c => env.getModuleIdxFor? c == some modIdx
              if !intraFile then
                let monoType :=
                  if ti.levelParams.isEmpty then ti.type
                  else ti.type.instantiateLevelParams ti.levelParams (ti.levelParams.map fun _ => Level.zero)
                let (res?, _) ← (do
                  let some r ← findDeclarationRanges? nm | return none
                  let startLine := r.range.pos.line
                  let endLine := r.range.endPos.line
                  if endLine < startLine || (endLine - startLine) > 45 then
                    return none
                  let ppFmt ← (PrettyPrinter.ppExpr monoType : MetaM Format).run'
                  let ppStr := ppFmt.pretty 120
                  return some (startLine, endLine, ppStr)
                : CoreM (Option (Nat × Nat × String))).toIO coreCtx { env := env }
                if let some (startLine, endLine, ppStr) := res? then
                  let binders := extractAllForallBinders monoType
                  let bindersJson := Json.arr (binders.toArray.map fun (n, b, dep) =>
                    Json.mkObj [("name", Json.str n), ("info", Json.str b), ("dep", Json.bool dep)])
                  let usedJson := Json.arr (used.map fun c => Json.str c.toString)
                  let obj := Json.mkObj [
                    ("module", Json.str modStr),
                    ("const_name", Json.str nm.toString),
                    ("start_line", Json.num startLine),
                    ("end_line", Json.num endLine),
                    ("used_count", Json.num used.size),
                    ("pp_type", Json.str ppStr),
                    ("binders", bindersJson),
                    ("used_constants", usedJson)
                  ]
                  IO.println obj.compress
                  emitted := emitted + 1
    catch ex =>
      IO.eprintln s!"SKIP {modStr}: {ex}"
