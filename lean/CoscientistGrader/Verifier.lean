import Lean
import Lean.Replay

namespace CoscientistGrader

open Lean

/-- Only the three standard classical Lean axioms are ever permitted. -/
def allowedAxioms : NameSet :=
  NameSet.empty
    |>.insert `propext
    |>.insert `Classical.choice
    |>.insert `Quot.sound

/-- Canonical built-in quotient constant names allowed in the trusted base environment. -/
def standardQuotNames : NameSet :=
  NameSet.empty
    |>.insert `Quot
    |>.insert `Quot.mk
    |>.insert `Quot.lift
    |>.insert `Quot.ind

/-- Root module namespaces that a candidate `.olean` may never directly import. -/
def forbiddenImportRoots : NameSet :=
  NameSet.empty
    |>.insert `Lean
    |>.insert `Lake

inductive ClaimKind where
  | direct
  | canonicalNegation
  deriving Repr, BEq

structure VerifyConfig where
  specModule : Name
  candidateOlean : System.FilePath
  submissionConst : Name
  expectedConst : Name
  claimKind : ClaimKind := .direct
  deriving Repr

structure VerifyReport where
  ok : Bool
  submissionConst : Name
  expectedConst : Name
  axioms : Array Name := #[]
  replayedConstants : Nat := 0
  candidateImports : Array Name := #[]
  error : Option String := none

def VerifyReport.toJson (r : VerifyReport) : Json :=
  Json.mkObj [
    ("ok", Json.bool r.ok),
    ("submission_const", Json.str r.submissionConst.toString),
    ("expected_const", Json.str r.expectedConst.toString),
    ("axioms", Json.arr (r.axioms.map (fun n => Json.str n.toString))),
    ("replayed_constants", Json.num r.replayedConstants),
    ("candidate_imports", Json.arr (r.candidateImports.map (fun n => Json.str n.toString))),
    ("error", match r.error with | some e => Json.str e | none => Json.null)
  ]

/-- Parse a dotted Lean identifier such as `Spec.TargetStatement`. -/
def parseLeanName (s : String) : Except String Name := do
  if s.isEmpty then
    throw "Empty Lean constant/module name"
  let parts := s.splitOn "."
  let mut nm := Name.anonymous
  for p in parts do
    if p.isEmpty then
      throw s!"Malformed Lean name '{s}'"
    nm := Name.str nm p
  pure nm

private structure AuditState where
  visited : NameSet := {}
  axioms : NameSet := {}
  error : Option String := none

private abbrev AuditM := StateT AuditState IO

private def failAudit (msg : String) : AuditM Unit :=
  modify fun st =>
    match st.error with
    | some _ => st
    | none => { st with error := some msg }

/--
Exhaustive transitive dependency & axiom audit directly over the verified `Kernel.Environment`.
Never trusts cached axiom lists or environment extensions.
-/
private partial def auditConst (env : Kernel.Environment) (name : Name) : AuditM Unit := do
  if (← get).error.isSome then
    return
  if (← get).visited.contains name then
    return
  modify fun st => { st with visited := st.visited.insert name }
  let some ci := env.find? name
    | failAudit s!"Referenced constant '{name}' is missing from verified kernel environment"
      return
  if ci.isUnsafe then
    failAudit s!"Proof transitively depends on unsafe constant '{name}'"
    return
  if ci.isPartial then
    failAudit s!"Proof transitively depends on partial constant '{name}'"
    return
  match ci with
  | .axiomInfo info =>
    modify fun st => { st with axioms := st.axioms.insert info.name }
    for dep in info.type.getUsedConstants do
      auditConst env dep
  | .defnInfo info =>
    if info.safety != .safe then
      failAudit s!"Proof transitively depends on non-safe definition '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .thmInfo info =>
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .opaqueInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe opaque constant '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .quotInfo info =>
    if !standardQuotNames.contains info.name then
      failAudit s!"Proof transitively depends on non-standard quotient constant '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
  | .inductInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe inductive '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.all do
      auditConst env dep
    for dep in info.ctors do
      auditConst env dep
  | .ctorInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe constructor '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    auditConst env info.induct
  | .recInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe recursor '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.all do
      auditConst env dep
    for rule in info.rules do
      for dep in rule.rhs.getUsedConstants do
        auditConst env dep

private def mkFail (cfg : VerifyConfig) (msg : String)
    (imports : Array Name := #[]) (replayed : Nat := 0) : VerifyReport :=
  {
    ok := false
    submissionConst := cfg.submissionConst
    expectedConst := cfg.expectedConst
    candidateImports := imports
    replayedConstants := replayed
    error := some msg
  }

/--
Verify an untrusted `Candidate.olean` against a locked trusted `Spec` module.
Key security invariants:
- Trusted `Spec` is loaded with `trustLevel := 0`, `plugins := #[]`, `loadExts := false`.
- Untrusted `Candidate.olean` is read as raw `ModuleData` via `Lean.readModuleData`
  inside an OS read-only no-network sandbox.
- For `ClaimKind.canonicalNegation` (DISPROOF), the checker constructs the canonical kernel
  expression `Expr.app (Expr.const `Not []) (Expr.const cfg.expectedConst [])` directly,
  AND independently verifies that `Spec.NegatedTargetStatement` agrees structurally with
  `_root_.Not Spec.TargetStatement` — defeating prelude/notation negation hijacking (Astra C4).
- Requires direct import of `Spec` and whole-module zero-sorry / zero-extra-axiom hygiene
  across every constant in `Candidate.olean` and `Spec`.
-/
def verifyCandidate (cfg : VerifyConfig) : IO VerifyReport := do
  let fail (msg : String) (imports : Array Name := #[]) (replayed : Nat := 0) : IO VerifyReport :=
    pure (mkFail cfg msg imports replayed)

  try
    Lean.initSearchPath (← Lean.findSysroot)

    -- 1. Load trusted Spec environment with zero trust level and no extensions/plugins.
    let baseEnv ← Lean.importModules #[{ module := cfg.specModule }] {} 0 #[] false false
    let baseKernelEnv := baseEnv.toKernelEnv

    -- 2. Validate that expectedConst exists in the locked Spec environment and is a closed `Prop`.
    let some expectedInfo := baseKernelEnv.find? cfg.expectedConst
      | return ← fail s!"Locked expected statement '{cfg.expectedConst}' not found in trusted spec module '{cfg.specModule}'"
    if !expectedInfo.levelParams.isEmpty then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' must not have universe parameters"
    if expectedInfo.isUnsafe || expectedInfo.isPartial then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' is unsafe or partial"
    match expectedInfo with
    | .axiomInfo _ =>
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' must not be an axiom"
    | _ => pure ()
    if expectedInfo.type != Expr.sort Level.zero then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' must have type Prop (got non-Prop type)"

    -- Construct the exact kernel target type (immune to source-level notation hijacking!).
    let targetExpr : Expr ←
      match cfg.claimKind with
      | .direct => pure (Expr.const cfg.expectedConst [])
      | .canonicalNegation =>
        -- Verify core `Not` exists in Init (not shadowed in Spec).
        if (baseKernelEnv.find? `Not).isNone then
          return ← fail "Core constant `Not` missing from trusted base environment"
        let canonicalNot := Expr.app (Expr.const `Not []) (Expr.const cfg.expectedConst [])
        -- Also verify that Spec.NegatedTargetStatement (if exported) matches canonical `Not expectedConst`!
        let negName := Name.str cfg.specModule "NegatedTargetStatement"
        match baseKernelEnv.find? negName with
        | some (.defnInfo negInfo) =>
          if negInfo.value != canonicalNot then
            return ← fail s!"Spec integrity violation: '{negName}' does not elaborate to canonical `_root_.Not {cfg.expectedConst}` (possible notation/prelude hijacking)"
        | some _ =>
          return ← fail s!"Spec integrity violation: '{negName}' is not a definition"
        | none =>
          return ← fail s!"Spec integrity violation: '{negName}' missing from spec module '{cfg.specModule}'"
        pure canonicalNot

    -- Audit all locally-declared constants in the locked Spec module so no unused `sorry` can lurk in Spec.
    let specModIdx? := baseEnv.getModuleIdx? cfg.specModule
    if let some specIdx := specModIdx? then
      let specConsts := baseEnv.header.moduleData[specIdx.toNat]!.constNames
      let (_, specAudit) ← (do
        for nm in specConsts do
          auditConst baseKernelEnv nm
      ).run {}
      if let some err := specAudit.error then
        return ← fail s!"Locked Spec module failed hygiene audit: {err}"
      for ax in specAudit.axioms do
        if !allowedAxioms.contains ax then
          return ← fail s!"Locked Spec module contains disallowed axiom '{ax}'"

    -- 3. Read Candidate.olean purely as raw inert data (NEVER via importModules!).
    let (modData, _region) ← Lean.readModuleData cfg.candidateOlean
    let importedModules := modData.imports.map (·.module)

    if modData.isModule then
      return ← fail "Candidate must not use the Lean `module` split-olean system (isModule=true is forbidden)" importedModules

    if modData.constNames.size != modData.constants.size then
      return ← fail s!"Malformed candidate .olean: constNames.size ({modData.constNames.size}) != constants.size ({modData.constants.size})" importedModules

    -- 4. Strictly validate candidate imports against trusted spec transitive import closure.
    let mut allowedImports : NameSet := {}
    for m in baseEnv.header.moduleNames do
      allowedImports := allowedImports.insert m

    let mut importsSpec := false
    for imp in modData.imports do
      if imp.importAll then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden `import all`" importedModules
      -- Lean 4.36+ automatically adds an implicit prelude `meta import Init` to every non-prelude file.
      if imp.isMeta && imp.module != `Init then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden `meta import`" importedModules
      if !imp.isExported then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden non-exported/private import" importedModules
      if forbiddenImportRoots.contains imp.module.getRoot then
        return ← fail s!"Candidate directly imports forbidden compiler/metaprogramming module '{imp.module}'" importedModules
      if !allowedImports.contains imp.module then
        return ← fail s!"Candidate imports unauthorized module '{imp.module}' not present in trusted spec import graph" importedModules
      if imp.module == cfg.specModule then
        importsSpec := true

    if !importsSpec then
      return ← fail s!"Candidate must directly import locked specification module '{cfg.specModule}'" importedModules

    -- 5. Validate candidate constants before kernel replay (no shadowing, no axioms, no unsafe/partial).
    let mut newConstants : Std.HashMap Name ConstantInfo := {}
    let mut candidateNameSet : NameSet := {}
    for i in [:modData.constNames.size] do
      let nm := modData.constNames[i]!
      let ci := modData.constants[i]!
      if nm != ci.name then
        return ← fail s!"Malformed candidate .olean: name table entry '{nm}' != constant name '{ci.name}'" importedModules
      if candidateNameSet.contains nm then
        return ← fail s!"Malformed candidate .olean: duplicate constant '{nm}'" importedModules
      if (baseKernelEnv.find? nm).isSome then
        return ← fail s!"Candidate attempts to shadow or overwrite existing trusted constant '{nm}'" importedModules
      if ci.isUnsafe then
        return ← fail s!"Candidate contains forbidden unsafe declaration '{nm}'" importedModules
      if ci.isPartial then
        return ← fail s!"Candidate contains forbidden partial declaration '{nm}'" importedModules
      match ci with
      | .axiomInfo _ =>
        return ← fail s!"Candidate declares forbidden axiom '{nm}' (custom axioms and native_decide are disallowed)" importedModules
      | .quotInfo _ =>
        return ← fail s!"Candidate declares forbidden quotient primitive '{nm}'" importedModules
      | .defnInfo info =>
        if info.safety != .safe then
          return ← fail s!"Candidate contains non-safe definition '{nm}'" importedModules
      | .opaqueInfo info =>
        if info.isUnsafe then
          return ← fail s!"Candidate contains unsafe opaque declaration '{nm}'" importedModules
      | _ => pure ()
      candidateNameSet := candidateNameSet.insert nm
      newConstants := newConstants.insert nm ci

    for (nm, ci) in newConstants.toList do
      match ci with
      | .inductInfo info =>
        for m in info.all do
          if !candidateNameSet.contains m then
            return ← fail s!"Malformed inductive '{nm}': mutual member '{m}' missing from candidate .olean" importedModules
        for c in info.ctors do
          if !candidateNameSet.contains c then
            return ← fail s!"Malformed inductive '{nm}': constructor '{c}' missing from candidate .olean" importedModules
      | .ctorInfo info =>
        if !candidateNameSet.contains info.induct then
          return ← fail s!"Malformed constructor '{nm}': parent inductive '{info.induct}' missing from candidate .olean" importedModules
      | .recInfo info =>
        for m in info.all do
          if !candidateNameSet.contains m then
            return ← fail s!"Malformed recursor '{nm}': parent inductive '{m}' missing from candidate .olean" importedModules
      | _ => pure ()

    if !candidateNameSet.contains cfg.submissionConst then
      return ← fail s!"Required submission theorem '{cfg.submissionConst}' was not declared by candidate" importedModules

    -- 6. Replay all candidate declarations through the Lean 4.36.0 kernel from scratch.
    let replayedEnv ← Lean.Kernel.Environment.replay newConstants baseKernelEnv

    -- 7. Confirm submissionConst is a universe-monomorphic kernel theorem matching `targetExpr`.
    let some subInfo := replayedEnv.find? cfg.submissionConst
      | return ← fail s!"Submission constant '{cfg.submissionConst}' missing after kernel replay" importedModules newConstants.size
    match subInfo with
    | .thmInfo info =>
      if !info.levelParams.isEmpty then
        return ← fail s!"Submission theorem '{cfg.submissionConst}' must not have universe parameters" importedModules newConstants.size
    | _ =>
      return ← fail s!"Submission '{cfg.submissionConst}' must be a `theorem`/`lemma`, not a definition/opaque/inductive" importedModules newConstants.size

    let witnessName := `_coscientist_kernel_verified_target
    if (replayedEnv.find? witnessName).isSome then
      return ← fail "Candidate unlawfully defined reserved verification symbol '_coscientist_kernel_verified_target'" importedModules newConstants.size

    let checkDecl := Declaration.thmDecl {
      name := witnessName
      levelParams := []
      type := targetExpr
      value := Expr.const cfg.submissionConst []
    }
    let finalEnv ←
      match replayedEnv.addDeclCore 0 0 checkDecl none with
      | .ok env => pure env
      | .error ex =>
        let msg ← (ex.toMessageData {}).toString
        return ← fail s!"Kernel rejected '{cfg.submissionConst}' as a proof of canonical target ({cfg.expectedConst}, kind={repr cfg.claimKind}): {msg}" importedModules newConstants.size

    -- 8. Exhaustive transitive dependency & axiom audit over `witnessName` AND every candidate declaration.
    let (_, targetAuditSt) ← (auditConst finalEnv witnessName).run {}
    if let some err := targetAuditSt.error then
      return ← fail err importedModules newConstants.size

    let mut badAxioms : Array Name := #[]
    let mut usedAxiomsList : Array Name := #[]
    for ax in targetAuditSt.axioms do
      usedAxiomsList := usedAxiomsList.push ax
      if !allowedAxioms.contains ax then
        badAxioms := badAxioms.push ax

    let sortedAxioms := usedAxiomsList.qsort (fun a b => a.toString < b.toString)

    if !badAxioms.isEmpty then
      let badStr := ", ".intercalate (badAxioms.toList.map Name.toString)
      return {
        ok := false
        submissionConst := cfg.submissionConst
        expectedConst := cfg.expectedConst
        axioms := sortedAxioms
        replayedConstants := newConstants.size
        candidateImports := importedModules
        error := some s!"Disallowed axioms detected in proof dependency graph: [{badStr}]"
      }

    let (_, wholeAuditSt) ← (do
      for nm in modData.constNames do
        auditConst finalEnv nm
    ).run {}
    if let some err := wholeAuditSt.error then
      return ← fail s!"Whole-module hygiene check failed: {err}" importedModules newConstants.size
    let mut unusedBadAxioms : Array Name := #[]
    for ax in wholeAuditSt.axioms do
      if !allowedAxioms.contains ax then
        unusedBadAxioms := unusedBadAxioms.push ax
    if !unusedBadAxioms.isEmpty then
      let badStr := ", ".intercalate (unusedBadAxioms.toList.map Name.toString)
      return {
        ok := false
        submissionConst := cfg.submissionConst
        expectedConst := cfg.expectedConst
        axioms := sortedAxioms
        replayedConstants := newConstants.size
        candidateImports := importedModules
        error := some s!"Candidate contains unused declaration(s) depending on disallowed axioms: [{badStr}]"
      }

    return {
      ok := true
      submissionConst := cfg.submissionConst
      expectedConst := cfg.expectedConst
      axioms := sortedAxioms
      replayedConstants := newConstants.size
      candidateImports := importedModules
      error := none
    }
  catch ex =>
    return {
      ok := false
      submissionConst := cfg.submissionConst
      expectedConst := cfg.expectedConst
      error := some s!"Verification exception: {ex}"
    }

end CoscientistGrader
