import Lean
open Lean

/-- Fast kernel scanner for self-contained Mathlib 4.36.0 Analysis theorems.
    Usage: `cd lean && lake env lean --run ../scripts/scan_analysis_modules.lean <Mod1> <Mod2> ...`
    Outputs one JSON object per self-contained monomorphic theorem with exact source line range
    and exact kernel dependency closure (`used_constants`). -/
def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  for modStr in args do
    let modName := modStr.toName
    try
      let env ← importModules #[{ module := modName }] {}
      let some modIdx := env.getModuleIdx? modName | continue
      let modData := env.header.moduleData[modIdx.toNat]!
      let mut emitted := 0
      for nm in modData.constNames do
        if let some (.thmInfo ti) := env.find? nm then
          if !nm.isInternal && !nm.isInternalDetail && ti.levelParams.isEmpty then
            let used := ti.value.getUsedConstants
            if used.size >= 6 then
              let intraFile := used.any fun c => env.getModuleIdxFor? c == some modIdx
              if !intraFile then
                let (ranges?, _) ← (findDeclarationRanges? nm : CoreM (Option DeclarationRanges)).toIO
                  { fileName := "<scan>", fileMap := default } { env := env }
                if let some r := ranges? then
                  let startLine := r.range.pos.line
                  let endLine := r.range.endPos.line
                  if endLine >= startLine && (endLine - startLine) <= 45 then
                    let usedJson := Json.arr (used.map (fun c => Json.str c.toString))
                    let obj := Json.mkObj [
                      ("module", Json.str modStr),
                      ("const_name", Json.str nm.toString),
                      ("start_line", Json.num startLine),
                      ("end_line", Json.num endLine),
                      ("used_count", Json.num used.size),
                      ("used_constants", usedJson)
                    ]
                    IO.println obj.compress
                    emitted := emitted + 1
    catch ex =>
      IO.eprintln s!"SKIP {modStr}: {ex}"
